from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .. import config
from ..providers.gemini_translation import GeminiTranslationModel
from .chunking import split_text
from .pdf_loader import extract_pdf_file, file_sha256

_TRANSLATION_PROMPT_VERSION = "medical-en-vi-v3"
_VIETNAMESE_MARKS = set(
    "ăâđêôơưĂÂĐÊÔƠƯ"
    "áàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợ"
    "úùủũụứừửữựýỳỷỹỵ"
    "ÁÀẢÃẠẤẦẨẪẬẮẰẲẴẶÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢ"
    "ÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ"
)
_NUMBER_PATTERN = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?!\w)")


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(config.PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(path)


class TranslationCache:
    """Small local SQLite cache keyed by source, model and glossary contents."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS translations (
                    cache_key TEXT PRIMARY KEY,
                    translated_text TEXT NOT NULL
                )
                """
            )

    def get(self, cache_key: str) -> str | None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            row = connection.execute(
                "SELECT translated_text FROM translations WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        return str(row[0]) if row else None

    def put(self, cache_key: str, translated_text: str) -> None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO translations(cache_key, translated_text) VALUES (?, ?)",
                (cache_key, translated_text),
            )


def _looks_vietnamese(text: str) -> bool:
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return False
    marked = sum(character in _VIETNAMESE_MARKS for character in letters)
    return marked >= 3 and marked / len(letters) >= 0.015


def _translation_segments(text: str) -> list[str]:
    """Keep paragraph boundaries where possible and cap each model request."""
    limit = config.PDF_TRANSLATION_CHUNK_CHARS
    if limit < 100:
        raise ValueError("PDF_TRANSLATION_CHUNK_CHARS must be at least 100.")

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    result: list[str] = []
    pending: list[str] = []
    pending_chars = 0
    for paragraph in paragraphs:
        if len(paragraph) > limit:
            if pending:
                result.append("\n\n".join(pending))
                pending, pending_chars = [], 0
            result.extend(split_text(paragraph, chunk_size=limit, overlap=0))
            continue
        added = len(paragraph) + (2 if pending else 0)
        if pending and pending_chars + added > limit:
            result.append("\n\n".join(pending))
            pending, pending_chars = [], 0
            added = len(paragraph)
        pending.append(paragraph)
        pending_chars += added
    if pending:
        result.append("\n\n".join(pending))
    return result


def _numeric_warnings(original: str, translated: str) -> list[str]:
    def markers(text: str):
        text = re.sub(r"(?<=\d),(?=\d)", ".", text.lower())
        text = text.replace("≤", "<=").replace("≥", ">=")
        return re.findall(
            r"\d+(?:\.\d+)?|[<>]=?|%|(?:mg|mmol|g)\s*/\s*(?:dl|l)|\b(?:mg|mcg|ml|kg|mmhg)\b", text
        )

    if markers(original) != markers(translated):
        return ["Số, thứ tự, dấu so sánh hoặc đơn vị khác bản gốc. Dùng nguyên văn."]
    return []


def translation_warnings(original, translated):
    issues = _numeric_warnings(original, translated)
    if original != translated:
        neg = r"\b(no|not|never|cannot|without|avoid|don't|không|tránh|đừng|chưa)\b"
        if bool(re.search(neg, original, re.I)) != bool(re.search(neg, translated, re.I)):
            issues.append("Kiểm tra từ phủ định trong bản dịch.")
        for token in ("insulin", "metformin", "hba1c", "glucagon"):
            if token in original.casefold() and token not in translated.casefold():
                issues.append(f"Kiểm tra thuật ngữ {token}.")
    return issues


def _load_glossary() -> tuple[list[dict[str, Any]], str]:
    glossary_path = config.PDF_GLOSSARY_PATH
    if not glossary_path.exists():
        return [], hashlib.sha256(b"[]").hexdigest()
    payload = json.loads(glossary_path.read_text(encoding="utf-8"))
    terms = payload.get("terms", []) if isinstance(payload, dict) else payload
    if not isinstance(terms, list):
        raise ValueError(f"Glossary must contain a list of terms: {glossary_path}")
    canonical = json.dumps(terms, ensure_ascii=False, sort_keys=True)
    return terms, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _cache_key(text: str, title: str, glossary_hash: str) -> str:
    material = "\n".join(
        [
            _TRANSLATION_PROMPT_VERSION,
            config.GEMINI_TRANSLATION_MODEL,
            glossary_hash,
            title,
            text,
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _translate_documents(
    documents: list[dict[str, Any]], report: dict[str, Any]
) -> list[dict[str, Any]]:
    glossary, glossary_hash = _load_glossary()
    cache = TranslationCache(config.PDF_TRANSLATION_CACHE_PATH)
    translator = GeminiTranslationModel()
    translated_count = 0
    vietnamese_count = 0
    review_count = 0

    translation_failed = False
    for document in documents:
        original_text = document.get("original_text") or document.get("text", "")
        segments: list[dict[str, Any]] = []
        for source_segment in _translation_segments(original_text):
            warnings = [document["extraction_warning"]] if document.get("extraction_warning") else []
            if _looks_vietnamese(source_segment):
                translated = source_segment
                language = "vi"
                status = "source_vietnamese"
                vietnamese_count += 1
            elif not config.PDF_TRANSLATION_ENABLED or translation_failed or warnings:
                translated = source_segment
                language = "en_or_mixed"
                status = "untranslated"
            else:
                key = _cache_key(source_segment, document["title"], glossary_hash)
                translated = cache.get(key)
                language = "en_or_mixed"
                try:
                    if translated is None:
                        translated = translator.translate(source_segment, document["title"], glossary)
                    warnings.extend(translation_warnings(source_segment, translated))
                    if not _looks_vietnamese(translated):
                        warnings.append("Chưa xác minh được ngôn ngữ bản dịch.")
                    if not warnings:
                        cache.put(key, translated)
                        translated_count += 1
                    status = "machine_translated"
                except Exception as exc:
                    translation_failed = True
                    report["translation_error"] = type(exc).__name__
                    translated, status = source_segment, "untranslated"
            if warnings:
                translated = source_segment
                status = "review_required"
                review_count += 1
            segments.append(
                {
                    "original_text": source_segment,
                    "text_vi": translated,
                    "source_language": language,
                    "translation_status": status,
                    "translation_warnings": warnings,
                }
            )
        document["translation_segments"] = segments
        statuses = {item["translation_status"] for item in segments}
        if "review_required" in statuses:
            document["translation_status"] = "review_required"
        elif "machine_translated" in statuses:
            document["translation_status"] = "machine_translated"
        elif "untranslated" in statuses:
            document["translation_status"] = "untranslated"
        else:
            document["translation_status"] = "source_vietnamese"

    report["translated_segments"] = translated_count
    report["vietnamese_segments_kept"] = vietnamese_count
    report["segments_requiring_review"] = review_count
    report["translation_model"] = (
        config.GEMINI_TRANSLATION_MODEL if config.PDF_TRANSLATION_ENABLED else "disabled"
    )
    report["glossary_path"] = _display_path(config.PDF_GLOSSARY_PATH)
    return documents


def process_pdf_corpus() -> dict[str, Any]:
    """Extract, translate and persist PDFs locally before Neo4j ingestion."""
    input_dir = config.PDF_INPUT_DIR
    input_dir.mkdir(parents=True, exist_ok=True)
    old_manifest = _read_json(config.PDF_PROCESSED_DOCUMENTS_PATH)
    old_report = _read_json(config.PDF_INGESTION_REPORT_PATH)
    ocr_config = {
        "version": 5,
        "paddle": os.getenv("PADDLE_OCR_DIR", ""),
        "languages_installed": [
            lang
            for lang in config.PDF_OCR_LANGUAGES.split("+")
            if config.TESSDATA_DIR and (config.TESSDATA_DIR / f"{lang}.traineddata").is_file()
        ],
        "languages": config.PDF_OCR_LANGUAGES,
        "dpi": config.PDF_OCR_DPI,
        "native_text_min_chars": config.PDF_NATIVE_TEXT_MIN_CHARS,
    }
    reuse_extraction = old_manifest.get("ocr_config") == ocr_config
    previous_documents = old_manifest.get("documents", [])
    previous_by_source: dict[str, list[dict[str, Any]]] = {}
    if isinstance(previous_documents, list):
        for document in previous_documents:
            if isinstance(document, dict):
                previous_by_source.setdefault(document.get("source_name", ""), []).append(document)
    previous_reports = {
        item.get("source_name"): item
        for item in old_report.get("files", [])
        if isinstance(item, dict) and item.get("source_name")
    }
    pdf_paths = sorted(
        (path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: path.as_posix().lower(),
    )

    documents: list[dict[str, Any]] = []
    file_reports: list[dict[str, Any]] = []
    for path in pdf_paths:
        relative_path = path.relative_to(input_dir).as_posix()
        current_digest = file_sha256(path)
        cached_report = previous_reports.get(relative_path, {})
        if (
            reuse_extraction
            and relative_path in previous_by_source
            and not any("OCR chưa" in p.get("warning", "") for p in cached_report.get("pages", []))
            and cached_report.get("source_sha256") == current_digest
        ):
            extracted = previous_by_source.get(relative_path, [])
            file_report = cached_report
        else:
            extracted, file_report = extract_pdf_file(path, input_dir)
        documents.extend(extracted)
        file_reports.append(file_report)

    report: dict[str, Any] = {
        "input_dir": _display_path(input_dir),
        "files_found": len(pdf_paths),
        "pages_processed": sum(item["page_count"] for item in file_reports),
        "pages_with_text": len(documents),
        "ocr_pages": sum(
            1
            for file_report in file_reports
            for page in file_report["pages"]
            if page["method"] in ("tesseract_ocr", "paddle_ocr")
        ),
        "empty_pages": sum(
            1 for file_report in file_reports for page in file_report["pages"] if page["empty"]
        ),
        "files": file_reports,
    }

    if documents:
        documents = _translate_documents(documents, report)
    else:
        report.update(
            {
                "translated_segments": 0,
                "vietnamese_segments_kept": 0,
                "segments_requiring_review": 0,
                "translation_model": "not_used",
                "glossary_path": _display_path(config.PDF_GLOSSARY_PATH),
            }
        )

    manifest = {
        "version": 5,
        "ocr_config": ocr_config,
        "translation_model": report["translation_model"],
        "documents": documents,
    }
    _write_json_atomic(config.PDF_PROCESSED_DOCUMENTS_PATH, manifest)
    _write_json_atomic(config.PDF_INGESTION_REPORT_PATH, report)
    return report
