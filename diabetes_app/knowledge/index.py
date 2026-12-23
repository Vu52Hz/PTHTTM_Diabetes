"""Offline BM25 and Vietnamese character n-gram embeddings. Optional local sentence encoder."""

import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .language import normalize

STOP = set(
    "la gi co khong va cua khi cho minh toi cac ban nao nhung giup xin khong hoi biet nhu the cach ve lam duoc bi mot nhieu".split()
)


def terms(text):
    return set(normalize(text).split()) - STOP


@lru_cache(maxsize=1)
def encoder(folder):
    from sentence_transformers import SentenceTransformer

    if not Path(folder).is_dir():
        raise ValueError("Thiếu thư mục mô hình embedding cục bộ.")
    return SentenceTransformer(folder, local_files_only=True, trust_remote_code=False, device="cpu")


class LocalIndex:
    def __init__(self, chunks):
        texts = [normalize(c["title"] + " " + c["title"] + " " + c["text"]) for c in chunks]
        self.bags = [Counter(t.split()) for t in texts]
        self.avg = np.mean([b.total() for b in self.bags])
        self.df = Counter(term for bag in self.bags for term in bag)
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.vectors = self.tfidf.fit_transform(texts)
        self.encoder = None
        self.status = "TF-IDF ký tự"
        folder = os.getenv("LOCAL_SENTENCE_MODEL", "")
        if folder:
            try:
                embed = encoder(folder)
                self.dense = embed.encode(
                    [c["title"] + ". " + c["text"] for c in chunks], normalize_embeddings=True
                )
                self.encoder = embed
                self.status = "Sentence Transformers tại máy"
            except Exception:
                self.status += " · không nạp được mô hình ngữ nghĩa"

    def scores(self, query):
        n = len(self.bags)
        words = terms(query)
        idf = {t: math.log1p((n - self.df[t] + 0.5) / (self.df[t] + 0.5)) for t in words}
        bm25 = [
            sum(
                idf[t] * bag[t] * 2.4 / (bag[t] + 1.4 * (0.25 + 0.75 * bag.total() / self.avg))
                for t in words
                if bag[t]
            )
            for bag in self.bags
        ]
        vector = (self.vectors @ self.tfidf.transform([normalize(query)]).T).toarray().ravel()
        if self.encoder is not None:
            semantic = self.dense @ self.encoder.encode([query], normalize_embeddings=True)[0]
            vector = 0.25 * vector + 0.75 * semantic
        return bm25, vector
