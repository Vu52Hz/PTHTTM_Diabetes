"""Measure extraction quality only when supplied with a human transcription."""

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from diabetes_app import config
from diabetes_app.knowledge.pdf_pipeline import translation_warnings


def distance(a, b):
    """Levenshtein with one DP row, for aligned pages."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, token in enumerate(a, 1):
        curr = [i]
        for j, other in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + int(token != other)))
        prev = curr
    return prev[-1]


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def evaluate(pages, truth):
    documents = {p["id"]: p for p in pages}
    if set(truth) - documents.keys():
        raise ValueError("Không tìm thấy mã trang đối chiếu trong dữ liệu.")
    segments = [s for p in pages for s in p["translation_segments"]]
    stats = dict(
        pages=len(pages),
        extraction=dict(Counter(p["extraction_method"] for p in pages)),
        tables=sum(len(p.get("tables", [])) for p in pages),
        pages_with_tables=sum(bool(p.get("tables")) for p in pages),
        segments=dict(Counter(s["translation_status"] for s in segments)),
        changed_segments=sum(s["original_text"] != s["text_vi"] for s in segments),
        warnings_in_changed_segments=sum(
            bool(translation_warnings(s["original_text"], s["text_vi"]))
            for s in segments
            if s["original_text"] != s["text_vi"]
        ),
        transcription_pages=len(truth),
        CER=None,
        WER=None,
    )
    for key, tokenize in [("CER", normalize), ("WER", lambda s: normalize(s).split())]:
        errors = count = 0
        for page, text in truth.items():
            ref = tokenize(text)
            if not ref:
                raise ValueError("Thiếu bản chép tay.")
            errors += distance(ref, tokenize(documents[page]["original_text"]))
            count += len(ref)
        if count:
            stats[key] = round(errors / count, 5)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=config.PDF_PROCESSED_DOCUMENTS_PATH)
    parser.add_argument("--reference", type=Path, help="JSON ánh xạ ID trang sang bản chép tay.")
    args = parser.parse_args()
    pages = json.loads(args.manifest.read_text("utf-8"))["documents"]
    truth = json.loads(args.reference.read_text("utf-8")) if args.reference else {}
    print(json.dumps(evaluate(pages, truth), ensure_ascii=False, indent=2))
