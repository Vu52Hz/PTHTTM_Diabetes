from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .. import config


def load_knowledge_documents(
    seed_path: Path | None = None,
    documents_dir: Path | None = None,
    *,
    curated_only: bool = False,
) -> list[dict[str, Any]]:
    """Optionally restrict publication to the two explicit JSON sources."""
    seed_path = seed_path or (config.PROJECT_ROOT / "data" / "seed_knowledge.json")
    documents_dir = documents_dir or (config.PROJECT_ROOT / "data" / "documents")
    documents = json.loads(seed_path.read_text(encoding="utf-8"))

    # Raw OCR and machine translation are staging files. Only edited summaries
    # or explicitly selected, reviewed pages are published.
    curated = seed_path.with_name("curated_knowledge.json")
    if curated_only or curated.is_file():
        documents.extend(json.loads(curated.read_text(encoding="utf-8")))

    if not curated_only:
        from .review import approved_pages

        documents.extend(approved_pages(seed_path.parent))
        documents.extend(_local_files(documents_dir))

    for document in documents:
        document.setdefault("source_id", document["id"])
        document.setdefault("source_name", document.get("title", document["id"]))
        document.setdefault("source_url", "")
    return documents


def _local_files(documents_dir: Path) -> list[dict[str, Any]]:
    documents = []
    for path in sorted(documents_dir.rglob("*")) if documents_dir.exists() else []:
        if (
            not path.is_file()
            or path.name.lower() == "readme.md"
            or path.suffix.lower() not in {".md", ".txt"}
        ):
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        relative = path.relative_to(documents_dir).as_posix()
        first_heading = re.search(r"(?m)^\s*#\s+(.+?)\s*$", text)
        title = first_heading.group(1).strip() if first_heading else path.stem.replace("_", " ")
        safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", relative).strip("_").lower()
        documents.append(
            {
                "id": f"file_{safe_id}",
                "source_id": f"file_{safe_id}",
                "title": title,
                "source_name": relative,
                "source_url": "",
                "text": text,
            }
        )

    return documents
