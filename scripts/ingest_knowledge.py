from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diabetes_app import config
from diabetes_app.knowledge.chunking import chunk_documents
from diabetes_app.knowledge.graph import publish
from diabetes_app.knowledge.loader import load_knowledge_documents
from diabetes_app.knowledge.pdf_pipeline import process_pdf_corpus
from diabetes_app.providers.embeddings import GeminiEmbeddingModel
from neo4j import GraphDatabase


def _safe_index_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid Neo4j index name: {name!r}")
    return name


def _create_indexes(session: Any) -> None:
    fulltext_name = _safe_index_name(config.RAG_FULLTEXT_INDEX)
    vector_name = _safe_index_name(config.RAG_VECTOR_INDEX)
    session.run(
        f"""
        CREATE FULLTEXT INDEX {fulltext_name} IF NOT EXISTS
        FOR (c:Chunk) ON EACH [c.title, c.text]
        """
    ).consume()
    session.run(
        f"""
        CREATE VECTOR INDEX {vector_name} IF NOT EXISTS
        FOR (c:Chunk) ON (c.embedding)
        OPTIONS {{
          indexConfig: {{
            `vector.dimensions`: {int(config.EMBEDDING_DIMENSION)},
            `vector.similarity_function`: 'COSINE'
          }}
        }}
        """
    ).consume()


def _upsert_documents(session: Any, chunks: list[dict[str, Any]]) -> None:
    documents: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        documents[chunk["source_id"]] = {
            "id": chunk["source_id"],
            "name": chunk.get("source_name") or chunk["source_id"],
            "url": chunk.get("source_url", ""),
        }
    session.run(
        """
        UNWIND $sources AS row
        MERGE (s:Source {id: row.id})
        SET s.name = row.name, s.url = row.url
        """,
        sources=list(documents.values()),
    ).consume()

    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        session.run(
            """
            UNWIND $chunks AS row
            MATCH (s:Source {id: row.source_id})
            MERGE (c:Chunk {id: row.id})
            WITH row,c,s,c.text AS previous_text
            SET c.title = row.title,
                c.text = row.text,
                c.document_id = row.document_id,
                c.source_id = row.source_id,
                c.chunk_index = row.chunk_index,
                c.chunk_count = row.chunk_count,
                c.source_name = row.source_name,
                c.source_url = row.source_url,
                c.text_vi = coalesce(row.text_vi,row.text),
                c.original_text = coalesce(row.original_text,''),
                c.page_start = row.page_start,
                c.page_end = row.page_end,
                c.extraction_method = coalesce(row.extraction_method,''),
                c.translation_status = row.translation_status,
                c.translation_warnings = coalesce(row.translation_warnings,[]),
                c.pipeline = 'diabetes_rag_v2',
                c.embedding = CASE WHEN row.embedding IS NOT NULL THEN row.embedding WHEN previous_text=row.text THEN c.embedding ELSE null END
            MERGE (c)-[:FROM_SOURCE]->(s)
            WITH c, row
            OPTIONAL MATCH (c)-[old:ABOUT]->(:Topic)
            DELETE old
            WITH DISTINCT c, row
            FOREACH (topic IN coalesce(row.topics, []) |
                MERGE (t:Topic {id:topic})
                MERGE (c)-[:ABOUT]->(t)
            )
            """,
            chunks=batch,
        ).consume()

    session.run(
        """
        UNWIND $types AS row
        MERGE (t:DiabetesType {id: row.id})
        SET t.name = row.name
        """,
        types=[
            {"id": "type_1", "name": "Tiểu đường type 1"},
            {"id": "type_2", "name": "Tiểu đường type 2"},
            {"id": "gestational", "name": "Tiểu đường thai kỳ"},
            {"id": "other_specific", "name": "Các type đặc hiệu khác"},
        ],
    ).consume()

    links = [
        (
            ["ada_classification_2026"],
            ["type_1", "type_2", "gestational", "other_specific"],
            "DESCRIBES",
        ),
        (["niddk_type_tests"], ["type_1"], "SUPPORTS_ASSESSMENT_OF"),
        (
            ["niddk_prevention"],
            ["type_2"],
            "HAS_GENERAL_PREVENTION_INFORMATION_FOR",
        ),
    ]
    for document_ids_for_link, type_ids, relationship in links:
        session.run(
            f"""
            MATCH (c:Chunk)
            WHERE c.document_id IN $document_ids
            MATCH (t:DiabetesType)
            WHERE t.id IN $type_ids
            MERGE (c)-[:{relationship}]->(t)
            """,
            document_ids=document_ids_for_link,
            type_ids=type_ids,
        ).consume()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chuẩn bị bản nháp PDF cục bộ. Mạng chỉ dùng khi có cờ riêng."
    )
    parser.add_argument("--translate", action="store_true", help="Gửi bản gốc tiếng Anh đến Gemini.")
    parser.add_argument(
        "--graph-only",
        action="store_true",
        help="Nạp dữ liệu đã duyệt và đồ thị lên Neo4j, không gửi Gemini.",
    )
    parser.add_argument("--publish", action="store_true", help="Gửi KB đến Gemini và cập nhật Neo4j.")
    args = parser.parse_args()
    config.PDF_TRANSLATION_ENABLED = args.translate
    if args.translate and not config.GEMINI_API_KEY:
        parser.error("Thiếu GEMINI_API_KEY")
    if args.graph_only and (args.publish or args.translate):
        parser.error("--graph-only không dùng cùng --publish hoặc --translate")
    pdf_report = {} if args.graph_only else process_pdf_corpus()
    print({key: value for key, value in pdf_report.items() if key != "files"})
    if not (args.publish or args.graph_only):
        return
    if not config.NEO4J_URI or not config.NEO4J_PASSWORD:
        raise SystemExit("Set NEO4J_URI and NEO4J_PASSWORD in the project .env before ingestion.")
    if args.publish and not config.GEMINI_API_KEY:
        raise SystemExit("Set GEMINI_API_KEY in the project .env before creating embeddings.")

    documents = load_knowledge_documents()
    chunks = chunk_documents(documents)
    if not chunks:
        raise SystemExit("No knowledge documents found to ingest.")

    if args.publish:
        model = GeminiEmbeddingModel()
        texts = [chunk["embedding_text"] for chunk in chunks]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 16):
            vectors.extend(model.embed(texts[start : start + 16]))
        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding count does not match the chunk count.")
        for chunk, vector in zip(chunks, vectors):
            if len(vector) != config.EMBEDDING_DIMENSION:
                raise RuntimeError(
                    f"Expected {config.EMBEDDING_DIMENSION} dimensions, got {len(vector)}."
                )
            chunk["embedding"] = vector

    driver = GraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD),
    )
    try:
        driver.verify_connectivity()
        with driver.session(database=config.NEO4J_DATABASE) as session:
            session.run(
                """
                CREATE CONSTRAINT source_id_unique IF NOT EXISTS
                FOR (s:Source) REQUIRE s.id IS UNIQUE
                """
            ).consume()
            session.run(
                """
                CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS
                FOR (c:Chunk) REQUIRE c.id IS UNIQUE
                """
            ).consume()
            session.run(
                """
                CREATE CONSTRAINT diabetes_type_id_unique IF NOT EXISTS
                FOR (t:DiabetesType) REQUIRE t.id IS UNIQUE
                """
            ).consume()
            session.run(
                "CREATE CONSTRAINT topic_id_unique IF NOT EXISTS FOR (t:Topic) REQUIRE t.id IS UNIQUE"
            ).consume()
            session.run(
                "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (n:MedicalEntity) REQUIRE n.id IS UNIQUE"
            ).consume()
            session.execute_write(_upsert_documents, chunks)
            session.execute_write(publish)
            _create_indexes(session)
            session.run("CALL db.awaitIndexes(300)").consume()
            vector_state = session.run(
                """
                SHOW VECTOR INDEXES YIELD name, state
                WHERE name = $index_name
                RETURN state
                """,
                index_name=config.RAG_VECTOR_INDEX,
            ).single()
            fulltext_state = session.run(
                """
                SHOW FULLTEXT INDEXES YIELD name, state
                WHERE name = $index_name
                RETURN state
                """,
                index_name=config.RAG_FULLTEXT_INDEX,
            ).single()
    finally:
        driver.close()

    print(f"Loaded source documents: {len(documents)}")
    print(
        "PDF pages processed: "
        f"{pdf_report.get('pages_processed', 0)}; "
        f"OCR pages: {pdf_report.get('ocr_pages', 0)}; "
        f"translated segments: {pdf_report.get('translated_segments', 0)}"
    )
    print(f"Created/updated chunks: {len(chunks)}")
    if args.graph_only:
        print("Đã nạp đồ thị và văn bản. Không tạo vector mới.")
        return
    print(f"Embedding model: {config.GEMINI_EMBEDDING_MODEL}")
    print(f"Embedding dimension: {config.EMBEDDING_DIMENSION}")
    print(f"Neo4j vector index: {vector_state['state'] if vector_state else 'not found'}")
    print(f"Neo4j full-text index: {fulltext_state['state'] if fulltext_state else 'not found'}")
    print("Ingestion completed. Start/restart Streamlit to use hybrid RAG.")


if __name__ == "__main__":
    main()
