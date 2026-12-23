from __future__ import annotations

import time
from collections.abc import Iterable

import numpy as np
import requests

from .. import config


class GeminiEmbeddingModel:
    """Gemini Embedding 2 client for document and retrieval-query vectors."""

    def __init__(self) -> None:
        self._endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{config.GEMINI_EMBEDDING_MODEL}:embedContent"
        )

    def _embed_one(self, text: str) -> list[float]:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is empty; add it to the project .env.")
        if not text.strip():
            raise ValueError("Cannot create an embedding from empty text.")

        response = None
        for attempt in range(4):
            response = requests.post(
                self._endpoint,
                headers={"x-goog-api-key": config.GEMINI_API_KEY},
                json={
                    "content": {"parts": [{"text": text}]},
                    "output_dimensionality": config.EMBEDDING_DIMENSION,
                },
                timeout=config.GEMINI_EMBEDDING_TIMEOUT_SECONDS,
            )
            if response.status_code not in {429, 500, 502, 503, 504} or attempt == 3:
                response.raise_for_status()
                break
            retry_after = response.headers.get("Retry-After", "")
            try:
                delay = float(retry_after)
            except ValueError:
                delay = 2**attempt
            time.sleep(min(max(delay, 0.5), 20.0))

        payload = response.json()
        values = payload.get("embedding", {}).get("values")
        if not isinstance(values, list):
            raise RuntimeError("Gemini response did not contain embedding.values.")
        if len(values) != config.EMBEDDING_DIMENSION:
            raise ValueError(
                "Gemini embedding dimension mismatch: expected "
                f"{config.EMBEDDING_DIMENSION}, got {len(values)}."
            )
        return np.asarray(values, dtype=np.float32).tolist()

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        # Gemini Embedding 2 uses an instruction in the text, not task_type.
        return self._embed_one(f"task: search result | query: {query}")


def cosine_similarity(left: list[float], right: list[float]) -> float:
    left_array = np.asarray(left, dtype=np.float32)
    right_array = np.asarray(right, dtype=np.float32)
    denominator = float(np.linalg.norm(left_array) * np.linalg.norm(right_array))
    if denominator == 0:
        return 0.0
    return float(np.dot(left_array, right_array) / denominator)
