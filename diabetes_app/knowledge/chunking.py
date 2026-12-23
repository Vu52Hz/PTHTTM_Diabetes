from __future__ import annotations

import re
from typing import Any

from .. import config


def split_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """Split text into overlapping windows, preferring sentence/word boundaries."""
    size = chunk_size or config.RAG_CHUNK_SIZE_CHARS
    overlap = config.RAG_CHUNK_OVERLAP_CHARS if overlap is None else overlap
    if size < 100:
        raise ValueError("RAG_CHUNK_SIZE_CHARS must be at least 100.")
    if overlap < 0 or overlap >= size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + size, len(normalized))
        if end < len(normalized):
            minimum_boundary = start + int(size * 0.55)
            punctuation = max(
                normalized.rfind(mark, minimum_boundary, end) for mark in (". ", "? ", "! ", "; ", ": ")
            )
            whitespace = normalized.rfind(" ", minimum_boundary, end)
            boundary = punctuation + 1 if punctuation >= 0 else whitespace
            if boundary > start:
                end = boundary

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap)
    return chunks


def chunk_documents(
    documents: list[dict[str, Any]],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[dict[str, Any]]:
    chunked: list[dict[str, Any]] = []
    for document in documents:
        translation_segments = document.get("translation_segments")
        if isinstance(translation_segments, list):
            page_document_id = document.get("document_id", document["source_id"])
            for index, segment in enumerate(translation_segments, start=1):
                original_text = str(segment.get("original_text", "")).strip()
                text_vi = str(segment.get("text_vi", "")).strip()
                if not original_text and not text_vi:
                    continue
                if text_vi and text_vi != original_text:
                    searchable_text = f"Tiếng Việt:\n{text_vi}\n\nVăn bản gốc:\n{original_text}"
                else:
                    searchable_text = text_vi or original_text
                chunked.append(
                    {
                        **document,
                        "document_id": page_document_id,
                        "id": f"{document['id']}::chunk::{index:04d}",
                        "chunk_index": index,
                        "chunk_count": len(translation_segments),
                        "text": searchable_text,
                        "text_vi": text_vi or original_text,
                        "original_text": original_text,
                        "translation_status": segment.get("translation_status", "untranslated"),
                        "translation_warnings": segment.get("translation_warnings", []),
                        "embedding_text": (
                            f"title: {document.get('title') or 'none'} | "
                            f"Vietnamese: {text_vi or original_text} | "
                            f"original: {original_text}"
                        ),
                    }
                )
            continue

        pieces = split_text(document.get("text", ""), chunk_size, overlap)
        for index, piece in enumerate(pieces, start=1):
            chunked.append(
                {
                    **document,
                    "document_id": document.get("document_id", document["id"]),
                    "id": f"{document['id']}::chunk::{index:04d}",
                    "chunk_index": index,
                    "chunk_count": len(pieces),
                    "text": piece,
                    "embedding_text": (f"title: {document.get('title') or 'none'} | text: {piece}"),
                }
            )
    return chunked
