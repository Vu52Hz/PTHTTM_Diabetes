from __future__ import annotations

from typing import Any

from .. import config
from ..providers.embeddings import GeminiEmbeddingModel, cosine_similarity
from .chunking import chunk_documents
from .graph import by_document, entities
from .index import LocalIndex
from .language import normalize as _normalize
from .language import topics
from .loader import load_knowledge_documents
from .neo4j import Neo4jKnowledgeBase


def _document_result(chunk: dict[str, Any], score: float, method: str) -> dict[str, Any]:
    return {
        "id": chunk["id"],
        "title": chunk["title"],
        "topics": chunk.get("topics", []),
        "text": chunk.get("text_vi") or chunk["text"],
        "source_url": chunk.get("source_url", ""),
        "source_name": chunk.get("source_name", ""),
        "original_text": chunk.get("original_text", ""),
        "page_start": chunk.get("page_start"),
        "page_end": chunk.get("page_end"),
        "translation_status": chunk.get("translation_status", ""),
        "translation_warnings": chunk.get("translation_warnings", []),
        "score": score,
        "retrieval_methods": [method],
    }


class KnowledgeBase:
    """Hybrid RAG retriever using Gemini vectors and Neo4j vector/full-text search."""

    def __init__(self, *, use_neo4j: bool = False):
        self.documents = load_knowledge_documents()
        self.chunks = chunk_documents(self.documents)
        self.vocabulary = {
            c["id"]: (_normalize(c["title"]), set(_normalize(c["title"] + " " + c["text"]).split()))
            for c in self.chunks
        }
        self.index = LocalIndex(self.chunks)
        self.mode = "hybrid"
        self.degraded = []
        self.embedding_model = GeminiEmbeddingModel()
        self._local_vectors: list[list[float]] | None = None
        self.embedding_status = "Gemini Embedding chưa được gọi"
        self.neo4j: Neo4jKnowledgeBase | None = None
        self.neo4j_status = "Kho cục bộ"
        self.retrieval_status = "Tìm theo từ khóa và chủ đề"

        if use_neo4j and config.NEO4J_URI and config.NEO4J_PASSWORD:
            candidate = None
            try:
                candidate = Neo4jKnowledgeBase(
                    config.NEO4J_URI,
                    config.NEO4J_USERNAME,
                    config.NEO4J_PASSWORD,
                    config.NEO4J_DATABASE,
                )
                candidate.verify()
                self.neo4j = candidate
                self.neo4j_status = f"Đã kết nối Neo4j database '{config.NEO4J_DATABASE}'"
            except Exception:
                if candidate is not None:
                    candidate.close()
                self.neo4j_status = "Không kết nối được Neo4j. Dùng kho cục bộ."

    def _ensure_local_vectors(self) -> list[list[float]]:
        if self._local_vectors is None:
            texts = [chunk["embedding_text"] for chunk in self.chunks]
            vectors = self.embedding_model.embed(texts)
            if len(vectors) != len(texts) or any(
                len(vector) != config.EMBEDDING_DIMENSION for vector in vectors
            ):
                raise ValueError("Kích thước embedding của tài liệu không khớp EMBEDDING_DIMENSION.")
            self._local_vectors = vectors
            self.embedding_status = (
                f"Đang dùng Gemini {config.GEMINI_EMBEDDING_MODEL} ({config.EMBEDDING_DIMENSION} chiều)"
            )
        return self._local_vectors

    def _local_retrieval(
        self,
        query: str,
        query_embedding: list[float] | None,
        candidates: int,
        include_semantic: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        query_terms = set(_normalize(query).split()) - set(
            "la gi thi sao cho toi biet hay nao co khong voi va nhung giup toi".split()
        )
        query_topics = topics(query)
        lexical: list[dict[str, Any]] = []
        if query_terms:
            normalized_query = _normalize(query)
            for chunk in self.chunks:
                title, terms = self.vocabulary[chunk["id"]]
                overlap = len(query_terms & terms)
                related = query_topics.intersection(chunk.get("topics", []))
                if overlap or related:
                    title_overlap = len(query_terms & set(title.split()))
                    score = (
                        overlap / max(1, len(terms) ** 0.5) + 0.28 * title_overlap + 1.2 * len(related)
                    )
                    if normalized_query in title:
                        score += 0.55
                    if related & {
                        "chamsoc",
                        "traicaytuoi",
                        "nuocep",
                        "tinhthan",
                        "trieuchung",
                        "nguyenhan",
                        "phongngua",
                        "cpeptide",
                        "dka",
                        "haduonghuyet",
                        "tukhangthe",
                    }:
                        score += 1.2
                    if query_topics and query_topics <= set(chunk.get("topics", [])):
                        score += 1.0
                    lexical.append(_document_result(chunk, score, "local_fulltext"))
            lexical.sort(key=lambda item: item["score"], reverse=True)

        semantic: list[dict[str, Any]] = []
        if query_embedding is not None and include_semantic:
            vectors = self._ensure_local_vectors()
            for chunk, vector in zip(self.chunks, vectors):
                score = cosine_similarity(query_embedding, vector)
                semantic.append(_document_result(chunk, score, "local_vector"))
            semantic.sort(key=lambda item: item["score"], reverse=True)
        return lexical[:candidates], semantic[:candidates]

    @staticmethod
    def _rank_scores(
        result_lists: list[list[dict[str, Any]]], rrf_k: int
    ) -> tuple[dict[str, float], dict[str, dict[str, Any]], dict[str, set[str]]]:
        populated = [items for items in result_lists if items]
        if not populated:
            return {}, {}, {}
        list_weight = 1.0 / len(populated)
        scores: dict[str, float] = {}
        best_result: dict[str, dict[str, Any]] = {}
        methods: dict[str, set[str]] = {}
        for items in populated:
            seen_in_list: set[str] = set()
            for rank, item in enumerate(items, start=1):
                item_id = str(item["id"])
                if item_id in seen_in_list:
                    continue
                seen_in_list.add(item_id)
                scores[item_id] = scores.get(item_id, 0.0) + (list_weight / (rrf_k + rank))
                methods.setdefault(item_id, set()).update(item.get("retrieval_methods", []))
                if item_id not in best_result:
                    best_result[item_id] = item
        return scores, best_result, methods

    def search(
        self,
        query: str,
        limit: int | None = None,
        *,
        allow_embedding: bool = False,
        entity_only: bool = False,
    ) -> list[dict[str, Any]]:
        self.degraded = []
        limit = max(1, int(limit or config.RAG_TOP_K))
        candidate_count = max(limit, limit * config.RAG_CANDIDATE_MULTIPLIER)
        query_embedding: list[float] | None = None
        self.embedding_status = "Không gửi dữ liệu đến Gemini"
        if allow_embedding and self.mode not in ("no_vector", "graph", "keyword") and not entity_only:
            try:
                query_embedding = self.embedding_model.embed_query(query)
                self.embedding_status = f"Gemini {config.GEMINI_EMBEDDING_MODEL}"
            except Exception:
                self.degraded.append("embedding_status")
                self.embedding_status = "Gemini không khả dụng. Dùng từ khóa."

        try:
            local_lexical, local_semantic = self._local_retrieval(
                query,
                query_embedding,
                candidate_count,
                include_semantic=self.neo4j is None,
            )
        except Exception:
            self.degraded.append("embedding_status")
            self.embedding_status = "Không tạo được vector tài liệu. Dùng từ khóa."
            local_lexical, local_semantic = self._local_retrieval(query, None, candidate_count)
        bm, vec = self.index.scores(query)

        def rank(values, method):
            return [
                _document_result(self.chunks[i], float(values[i]), method)
                for i in sorted(range(len(values)), key=lambda k: -values[k])[:candidate_count]
                if values[i] > 0
            ]

        words = rank(bm, "bm25")
        vectors = rank(vec, "offline_vector")
        links = by_document(query)
        remote_docs = set()
        if self.neo4j and self.mode != "no_graph" and entities(query):
            try:
                remote_docs = self.neo4j.medical_documents(entities(query))
            except Exception:
                self.degraded.append("neo4j_entities")
        linked = []
        for chunk in self.chunks:
            doc_id = chunk["document_id"]
            if doc_id in links:
                weight = sum(1 / row["hop"] for row in links[doc_id])
                linked.append(
                    _document_result(
                        chunk, weight, "neo4j_path" if doc_id in remote_docs else "local_path"
                    )
                )
        linked.sort(key=lambda d: -d["score"])
        if self.mode in ("keyword", "vector", "graph"):
            pure = {"keyword": words, "vector": vectors, "graph": linked}[self.mode]
            for result in pure:
                result["graph_edges"] = (
                    links.get(result["id"].split("::")[0], []) if self.mode == "graph" else []
                )
            return pure[:limit]
        neo4j_lexical: list[dict[str, Any]] = []
        neo4j_semantic: list[dict[str, Any]] = []
        if self.neo4j is not None and not entity_only:
            try:
                neo4j_lexical = self.neo4j.search_fulltext(
                    query, candidate_count, config.RAG_FULLTEXT_INDEX
                )
            except Exception:
                self.degraded.append("neo4j_status")
                self.neo4j_status = "Neo4j chưa có chỉ mục toàn văn."
            if query_embedding is not None:
                try:
                    neo4j_semantic = self.neo4j.search_vector(
                        query_embedding,
                        candidate_count,
                        config.RAG_VECTOR_INDEX,
                    )
                except Exception:
                    self.degraded.append("neo4j_status")
                    self.neo4j_status = (
                        "Neo4j đã kết nối; vector index chưa sẵn sàng. "
                        "Kiểm tra lại chỉ mục trước khi dùng tìm kiếm vector."
                    )

        # Refuse stale Neo4j hits from previous PDF ingestions or foreign corpora.
        allowed = {d["id"]: d.get("text_vi") or d["text"] for d in self.chunks}

        def current(items):
            return [d for d in items if allowed.get(d["id"]) == d["text"]]

        neo4j_lexical, neo4j_semantic = current(neo4j_lexical), current(neo4j_semantic)
        graph = []
        if self.neo4j and not entity_only and self.mode != "no_graph" and topics(query):
            try:
                graph = current(self.neo4j.search_topics(sorted(topics(query)), candidate_count))
            except Exception:
                self.degraded.append("neo4j_status")
                self.neo4j_status = "Không truy xuất được quan hệ chủ đề."
        if self.mode == "no_graph":
            graph, linked, links = [], [], {}
        if self.mode == "no_vector":
            vectors, local_semantic, neo4j_semantic = [], [], []
        lexical_scores, lexical_results, lexical_methods = self._rank_scores(
            [neo4j_lexical, local_lexical, words, graph, linked[:candidate_count]], config.RAG_RRF_K
        )
        semantic_scores, semantic_results, semantic_methods = self._rank_scores(
            [neo4j_semantic, local_semantic, vectors], config.RAG_RRF_K
        )
        alpha = min(1.0, max(0.0, config.RAG_HYBRID_ALPHA))
        if not semantic_scores:
            alpha = 0.0
        elif not lexical_scores:
            alpha = 1.0
        all_ids = set(lexical_scores) | set(semantic_scores)
        fused: list[dict[str, Any]] = []
        known_topics = {d["id"]: d.get("topics", []) for d in self.chunks}
        priors = {r["id"]: r["score"] for r in local_lexical}
        bm25 = {r["id"]: r["score"] for r in words}
        vector_scores = {r["id"]: r["score"] for r in vectors}
        wanted = topics(query)
        for item_id in all_ids:
            result = semantic_results.get(item_id) or lexical_results[item_id]
            result["topics"] = known_topics.get(item_id, [])
            semantic_score = semantic_results.get(item_id, {}).get("score", 0.0)
            lexical_score = lexical_results.get(item_id, {}).get("score", 0.0)
            methods = sorted(lexical_methods.get(item_id, set()) | semantic_methods.get(item_id, set()))
            score = alpha * semantic_scores.get(item_id, 0.0) + (1.0 - alpha) * lexical_scores.get(
                item_id, 0.0
            )
            doc_links = links.get(item_id.split("::")[0], [])
            # Keep independent signals so a lexical score is never used as a cosine.
            if self.mode != "no_rerank":
                topic_fit = len(wanted.intersection(result["topics"]))
                graph_weight = sum(1 / e["hop"] for e in doc_links)
                score = (
                    score * config.RAG_RRF_K
                    + priors.get(item_id, 0)
                    + 0.08 * bm25.get(item_id, 0)
                    + 0.8 * vector_scores.get(item_id, 0)
                    + 0.5 * topic_fit
                    + 0.17 * min(2, graph_weight)
                )
                if not (wanted - {"tongquan"}) and wanted and "tongquan" in result["topics"]:
                    score += 1
            fused.append(
                {
                    **result,
                    "score": float(score),
                    "graph_edges": doc_links,
                    "semantic_score": semantic_score,
                    "lexical_score": lexical_score,
                    "retrieval_methods": methods,
                }
            )
        fused.sort(key=lambda item: (-item["score"], -item["lexical_score"], item["id"]))
        self.retrieval_status = f"{len(fused)} ứng viên · " + (
            "từ khóa và vector" if semantic_scores else "từ khóa"
        )
        return fused[:limit]

    def close(self) -> None:
        if self.neo4j is not None:
            self.neo4j.close()
