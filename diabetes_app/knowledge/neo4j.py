from __future__ import annotations

import re
from typing import Any

from neo4j import GraphDatabase, Query


class Neo4jKnowledgeBase:
    """Neo4j vector and full-text retriever for source-linked knowledge chunks."""

    def __init__(self, uri: str, username: str, password: str, database: str = "neo4j"):
        self.database = database
        self.driver = GraphDatabase.driver(
            uri,
            auth=(username, password),
            connection_timeout=4,
            connection_acquisition_timeout=6,
            max_transaction_retry_time=4,
        )

    def verify(self) -> None:
        self.driver.verify_connectivity()

    @staticmethod
    def _lucene_query(query: str) -> str:
        tokens = re.findall(r"[\wÀ-ỹ]+", query.lower(), flags=re.UNICODE)
        unique_tokens = list(dict.fromkeys(token for token in tokens if len(token) > 1))
        return " OR ".join(f'"{token}"' for token in unique_tokens[:30])

    @staticmethod
    def _record_to_result(record: Any, method: str) -> dict[str, Any]:
        return {
            "id": record["id"],
            "title": record["title"],
            "text": record["text"],
            "original_text": record["original_text"] or "",
            "source_url": record["source_url"] or "",
            "source_name": record["source_name"] or "",
            "page_start": record["page_start"],
            "page_end": record["page_end"],
            "extraction_method": record["extraction_method"] or "",
            "translation_status": record["translation_status"] or "",
            "translation_warnings": record["translation_warnings"] or [],
            "score": float(record["score"]),
            "retrieval_methods": [method],
        }

    def search_fulltext(
        self, query: str, limit: int, index_name: str = "kb_chunk_search"
    ) -> list[dict[str, Any]]:
        lucene_query = self._lucene_query(query)
        if not lucene_query:
            return []
        cypher = """
        CALL db.index.fulltext.queryNodes($index_name, $lucene, {limit: $limit})
        YIELD node, score
        OPTIONAL MATCH (node)-[:FROM_SOURCE]->(source:Source)
        RETURN node.id AS id,
               node.title AS title,
               coalesce(node.text_vi, node.text) AS text,
               coalesce(node.original_text, '') AS original_text,
               coalesce(node.source_url, source.url, '') AS source_url,
               coalesce(node.source_name, source.name, '') AS source_name,
               node.page_start AS page_start,
               node.page_end AS page_end,
               coalesce(node.extraction_method, '') AS extraction_method,
               coalesce(node.translation_status, '') AS translation_status,
               coalesce(node.translation_warnings, []) AS translation_warnings,
               score
        ORDER BY score DESC
        LIMIT $limit
        """
        with self.driver.session(database=self.database) as session:
            records = session.run(
                Query(cypher, timeout=5),
                index_name=index_name,
                lucene=lucene_query,
                limit=int(limit),
            )
            return [self._record_to_result(record, "neo4j_fulltext") for record in records]

    def search_vector(
        self,
        embedding: list[float],
        limit: int,
        index_name: str = "kb_chunk_vector_768",
    ) -> list[dict[str, Any]]:
        cypher = """
        CALL db.index.vector.queryNodes($index_name, $limit, $embedding)
        YIELD node, score
        OPTIONAL MATCH (node)-[:FROM_SOURCE]->(source:Source)
        RETURN node.id AS id,
               node.title AS title,
               coalesce(node.text_vi, node.text) AS text,
               coalesce(node.original_text, '') AS original_text,
               coalesce(node.source_url, source.url, '') AS source_url,
               coalesce(node.source_name, source.name, '') AS source_name,
               node.page_start AS page_start,
               node.page_end AS page_end,
               coalesce(node.extraction_method, '') AS extraction_method,
               coalesce(node.translation_status, '') AS translation_status,
               coalesce(node.translation_warnings, []) AS translation_warnings,
               score
        ORDER BY score DESC
        LIMIT $limit
        """
        with self.driver.session(database=self.database) as session:
            records = session.run(
                Query(cypher, timeout=5),
                index_name=index_name,
                limit=int(limit),
                embedding=embedding,
            )
            return [self._record_to_result(record, "neo4j_vector") for record in records]

    def search_topics(self, topics: list[str], limit: int) -> list[dict[str, Any]]:
        cypher = """
        MATCH (t:Topic)<-[:ABOUT]-(c:Chunk)-[:FROM_SOURCE]->(s:Source)
        WHERE t.id IN $topics AND c.pipeline = 'diabetes_rag_v2'
        WITH c, s, count(DISTINCT t) AS relevance
        RETURN c.id AS id, c.title AS title, coalesce(c.text_vi, c.text) AS text,
               c.original_text AS original_text, s.url AS source_url, s.name AS source_name,
               c.page_start AS page_start, c.page_end AS page_end,
               c.extraction_method AS extraction_method, c.translation_status AS translation_status, c.translation_warnings AS translation_warnings,
               relevance AS score ORDER BY score DESC, id LIMIT $limit
        """
        with self.driver.session(database=self.database) as session:
            return [
                self._record_to_result(r, "neo4j_topic")
                for r in session.run(Query(cypher, timeout=5), topics=topics, limit=limit)
            ]

    def medical_documents(self, entity_ids):
        # The assessment only sends vocabulary IDs to this endpoint.
        cypher = """
        MATCH path=(n:MedicalEntity)-[*1..2]-(m:MedicalEntity)
        WHERE n.id IN $ids AND all(r IN relationships(path) WHERE r.pipeline='gc_graph_v3' AND r.evidence IS NOT NULL)
        UNWIND relationships(path) AS fact
        RETURN DISTINCT fact.evidence AS doc LIMIT 80
        """
        with self.driver.session(database=self.database) as session:
            return {r["doc"] for r in session.run(Query(cypher, timeout=5), ids=list(entity_ids))}

    def close(self) -> None:
        self.driver.close()
