"""Local editorial overlay. Changing a staged page or its PDF invalidates approval."""

import hashlib
import json
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4

from .. import config
from .pdf_loader import file_sha256
from .pdf_pipeline import translation_warnings

_lock = Lock()


def signature(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def page_source(doc):
    root = config.PDF_INPUT_DIR.resolve()
    path = (root / doc["source_name"]).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() != ".pdf":
        raise ValueError("Không tìm thấy PDF gốc.")
    return path


def apply_review(doc, values):
    source = doc["translation_segments"]
    if not values or len(values) != len(source):
        raise ValueError("Số đoạn cần khớp bản gốc.")
    segments = []
    for i, (seg, value) in enumerate(zip(source, values), 1):
        issues = translation_warnings(seg["original_text"], value)
        if not value.strip() or issues:
            raise ValueError(f"Đoạn {i} cần đối chiếu. " + " ".join(issues))
        segments.append(
            {
                **seg,
                "text_vi": value.strip(),
                "translation_status": "human_reviewed",
                "translation_warnings": [],
            }
        )
    return {**doc, "translation_status": "human_reviewed", "translation_segments": segments}


def update(doc, values=None):
    path = config.PROJECT_ROOT / "data/reviewed_pages.json"
    with _lock:
        records = read(path)
        if values is None:
            records.pop(doc["id"], None)
        else:
            if file_sha256(page_source(doc)) != doc.get("source_sha256"):
                raise ValueError("PDF đã thay đổi. Cần trích xuất lại.")
            checked = apply_review(doc, values)
            records[doc["id"]] = {
                "source": signature(doc),
                "values": values,
                "approved": signature(checked),
                "date": datetime.now(timezone.utc).isoformat(),
            }
        tmp = path.with_suffix(".json." + uuid4().hex)
        tmp.write_text(json.dumps(records, ensure_ascii=False, indent=2), "utf-8")
        tmp.replace(path)


def approved_pages(folder):
    legacy = read(folder / "approved_pdf_pages.json")
    approved = read(folder / "reviewed_pages.json")
    if not (approved or legacy):
        return
    files = {}
    for doc in read(config.PDF_PROCESSED_DOCUMENTS_PATH).get("documents", []):
        key = doc["id"]
        if key not in approved and key not in legacy:
            continue
        try:
            path = page_source(doc)
            if path not in files:
                files[path] = file_sha256(path)
            if files[path] != doc.get("source_sha256"):
                continue
            if key in approved:
                entry = approved[key]
                if entry["source"] != signature(doc):
                    continue
                checked = apply_review(doc, entry["values"])
                if signature(checked) == entry["approved"]:
                    yield checked
            elif (
                legacy.get(key) == signature(doc) and doc.get("translation_status") != "review_required"
            ):
                yield doc
        except (ValueError, KeyError, TypeError, OSError):
            continue
