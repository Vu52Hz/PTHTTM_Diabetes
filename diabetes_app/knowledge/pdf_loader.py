from __future__ import annotations

import hashlib
import os
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any

import pymupdf

from .. import config


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_id(relative_path: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(relative_path).stem).strip("_").lower()
    path_hash = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:10]
    return f"pdf_{stem or 'document'}_{path_hash}"


def clean_text(text: str, page_number: int | None = None) -> str:
    """Drop print marks, standalone page numbers and repeated InDesign footers."""
    text = unicodedata.normalize("NFC", text).replace("\xad", "").replace("\x07", "")
    text = re.sub(r"(?i)BMC_Diabetes_Handout\S*\.indd.*", "", text)
    lines = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line or re.fullmatch(
            r"(?:\d\d-\d\d-2024\s+\d\d:\d\d:\d\d\s*)+|SÁCH TÀI NGUYÊN VỀ BỆNH TIỂU ĐƯỜNG(?: \d+)?",
            line,
        ):
            continue
        lines.append(line)
    # Keep numbers inside tables, including repeated values.
    if page_number is not None:
        if lines and lines[0] == str(page_number):
            lines.pop(0)
        if lines and lines[-1] == str(page_number):
            lines.pop()
    return "\n".join(lines)


def _prepare_tesseract() -> str | None:
    tessdata_dir = config.TESSDATA_DIR
    if tessdata_dir and tessdata_dir.is_dir():
        if all(
            (tessdata_dir / f"{lang}.traineddata").is_file()
            for lang in config.PDF_OCR_LANGUAGES.split("+")
        ):
            return str(tessdata_dir)  # PyMuPDF includes the OCR engine.
    if config.TESSERACT_CMD:
        executable = Path(config.TESSERACT_CMD).expanduser()
        if not executable.is_absolute():
            executable = config.project_path(config.TESSERACT_CMD, config.TESSERACT_CMD)
        if not executable.is_file():
            raise FileNotFoundError(f"TESSERACT_CMD does not point to an executable file: {executable}")
        os.environ["PATH"] = str(executable.parent) + os.pathsep + os.environ.get("PATH", "")
        if tessdata_dir is None:
            inferred_tessdata = executable.parent / "tessdata"
            if inferred_tessdata.is_dir():
                tessdata_dir = inferred_tessdata
    elif not shutil.which("tesseract") and not os.environ.get("TESSDATA_PREFIX"):
        raise RuntimeError(
            "This PDF page needs OCR, but Tesseract was not found. Install Tesseract, "
            "install the configured language data, or set TESSERACT_CMD in .env."
        )

    if tessdata_dir and not tessdata_dir.is_dir():
        raise FileNotFoundError(f"TESSDATA_DIR does not exist: {tessdata_dir}")
    return str(tessdata_dir) if tessdata_dir else None


def paddle_text(page):
    """Optional PaddleOCR 2.x using preinstalled offline model directories."""
    import numpy as np
    from paddleocr import PaddleOCR

    root = Path(os.environ["PADDLE_OCR_DIR"])
    if not all((root / d).is_dir() for d in ("det", "rec", "cls")):
        raise ValueError("Thiếu mô hình PaddleOCR.")
    engine = PaddleOCR(
        lang="vi",
        use_gpu=False,
        use_angle_cls=True,
        show_log=False,
        det_model_dir=str(root / "det"),
        rec_model_dir=str(root / "rec"),
        cls_model_dir=str(root / "cls"),
    )
    pix = page.get_pixmap(dpi=config.PDF_OCR_DPI, colorspace=pymupdf.csRGB, alpha=False)
    rows = (
        engine.ocr(
            np.frombuffer(pix.samples, dtype=np.uint8)
            .reshape(pix.height, pix.width, 3)[:, :, ::-1]
            .copy(),
            cls=True,
        )[0]
        or []
    )
    return "\n".join(row[1][0] for row in rows), round(
        sum(row[1][1] for row in rows) / max(1, len(rows)), 3
    )


def extract_pdf_file(path: Path, input_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract one page per document, using OCR only when the text layer is sparse."""
    relative_path = path.relative_to(input_dir).as_posix()
    source_id = _source_id(relative_path)
    digest = file_sha256(path)
    pages: list[dict[str, Any]] = []
    page_report: list[dict[str, Any]] = []
    tessdata: str | None = None

    try:
        pdf = pymupdf.open(path)
    except Exception as exc:
        raise RuntimeError(f"Could not open PDF {relative_path}: {exc}") from exc

    with pdf:
        metadata = pdf.metadata or {}
        title = (metadata.get("title") or "").strip() or path.stem.replace("_", " ")
        page_count = pdf.page_count
        for page_index in range(page_count):
            page = pdf.load_page(page_index)
            page_number = page_index + 1
            # Preserve PDF reading order in multi-column journal articles.
            text = clean_text(page.get_text("text", sort=False), page_number)
            native_chars = sum(ch.isalpha() for ch in text)
            method = "native_text"
            warning = ""
            confidence = None
            tables = []
            damaged = text.count("\ufffd") > 2 or "(cid:" in text
            if damaged or (native_chars < config.PDF_NATIVE_TEXT_MIN_CHARS and page.get_images()):
                try:
                    if tessdata is None:
                        tessdata = _prepare_tesseract()
                    layer = page.get_textpage_ocr(
                        language=config.PDF_OCR_LANGUAGES,
                        dpi=config.PDF_OCR_DPI,
                        full=True,
                        tessdata=tessdata,
                    )
                    candidate = clean_text(page.get_text("text", textpage=layer, sort=True), page_number)
                    if sum(ch.isalpha() for ch in candidate) > (0 if damaged else native_chars + 20):
                        text, method = candidate, "tesseract_ocr"
                        warning = "Kiểm tra OCR, thứ tự cột và đơn vị trước khi công bố."
                except Exception as exc:
                    warning = f"OCR chưa chạy được ({type(exc).__name__}). Kiểm tra tessdata."
                if os.getenv("PADDLE_OCR_DIR"):
                    try:
                        other, score = paddle_text(page)
                        other = clean_text(other, page_number)
                        if (
                            other
                            and (method != "tesseract_ocr" or len(other) > len(text))
                            and score >= 0.65
                        ):
                            text, method, confidence = other, "paddle_ocr", score
                            warning = "Kiểm tra bản PaddleOCR trước khi công bố."
                    except Exception as exc:
                        warning += f" PaddleOCR không khả dụng ({type(exc).__name__})."
            if native_chars >= 40:
                try:
                    tables = [
                        t.extract()
                        for t in page.find_tables().tables
                        if t.row_count > 1 and t.col_count > 1
                    ]
                except Exception:
                    warning = warning or "Không kiểm tra được cấu trúc bảng."
            if tables:
                warning = warning or "Đối chiếu cột, hàng và đơn vị trong bảng."
            if sum(ch.isalpha() for ch in text) < 40:
                warning = warning or "Trang ít chữ, bìa hoặc bảng ảnh."
            if damaged:
                warning = warning or "Lớp văn bản lỗi."
            page_report.append(
                {
                    "page": page_number,
                    "method": method,
                    "warning": warning,
                    "table_count": len(tables),
                    "confidence": confidence,
                    "native_text_chars": native_chars,
                    "extracted_chars": len(text),
                    "empty": not bool(text),
                }
            )
            if not text:
                continue

            page_id = f"{source_id}::page::{page_number:04d}"
            pages.append(
                {
                    "id": page_id,
                    "document_id": source_id,
                    "source_id": source_id,
                    "title": title,
                    "source_name": relative_path,
                    "source_url": "",
                    "text": text,
                    "original_text": text,
                    "page_start": page_number,
                    "page_end": page_number,
                    "tables": tables,
                    "ocr_confidence": confidence,
                    "extraction_method": method,
                    "extraction_warning": warning,
                    "source_sha256": digest,
                }
            )

    return pages, {
        "source_id": source_id,
        "source_name": relative_path,
        "source_sha256": digest,
        "page_count": page_count,
        "pages": page_report,
    }
