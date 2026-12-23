"""In-memory export with embedded Vietnamese fonts, without raw answers or chat history."""

import os
from pathlib import Path

import pymupdf as pdf


def report_bytes(assessment):
    files = [
        os.getenv("GLUCOCARE_FONT", ""),
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    fontfile = next((x for x in files if Path(x).is_file()), None)
    if not fontfile:
        raise FileNotFoundError("Cần cấu hình GLUCOCARE_FONT để xuất tiếng Việt.")
    face = pdf.Font(fontfile=fontfile)
    blue = (0.025, 0.28, 0.66)
    ink = (0.09, 0.19, 0.32)
    with pdf.open() as doc:

        def new_page():
            p = doc.new_page(width=595, height=842)
            p.insert_font(fontname="Viet", fontfile=fontfile)
            p.draw_rect((0, 0, 595, 88), fill=blue, color=None)
            p.insert_text(
                (40, 42),
                "GlucoCare   /   Kết quả khảo sát",
                fontname="Viet",
                fontsize=20,
                color=(1, 1, 1),
            )
            p.insert_text(
                (40, 65),
                "Tài liệu nghiên cứu  •  Không dùng để chẩn đoán hoặc điều trị",
                fontname="Viet",
                fontsize=10,
                color=(0.86, 0.96, 1),
            )
            p.insert_text(
                (40, 813),
                f"Chỉ chia sẻ với người bạn tin cậy.                                      GlucoCare   /   {len(doc)}",
                fontname="Viet",
                fontsize=10,
                color=blue,
            )
            return p, 119

        p, y = new_page()

        def paragraph(text, heading=False):
            nonlocal p, y
            size = 14 if heading else 11
            lines = []
            line = ""
            for token in text.replace("**", "").split():
                if line and face.text_length(line + " " + token, fontsize=size) > 508:
                    lines.append(line)
                    line = ""
                while face.text_length(token, fontsize=size) > 508:
                    n = 1
                    while face.text_length(token[: n + 1], fontsize=size) <= 508:
                        n += 1
                    lines.append(token[:n])
                    token = token[n:]
                line = (line + " " + token).strip()
            lines.append(line)
            if y > 785 - min(130, len(lines) * 17) or (heading and y > 715):
                p, y = new_page()
            for line in lines:
                if y > 785:
                    p, y = new_page()
                p.insert_text(
                    (40, y), line, fontname="Viet", fontsize=size, color=blue if heading else ink
                )
                y += 21 if heading else 16
            y += 6

        for i, item in enumerate(assessment["summary"].split("\n\n")):
            paragraph(item, i == 0)
        for warning in assessment.get("model_warnings", []):
            paragraph(warning)
        for task, outputs in assessment["comparison"].items():
            for key, pred in outputs.items():
                if pred:
                    label = "Cần xem lại" if pred.get("needs_review") else pred["predicted_label"]
                    paragraph(f"{task.upper()} · {key.upper()} · {label}", True)
                    paragraph(
                        pred["model_name"]
                        + " / "
                        + pred["model_version"]
                        + "   •   "
                        + "   ".join(
                            f"Nhóm {k} = {v:.1%}" for k, v in pred["class_probabilities"].items()
                        )
                    )
        if assessment["evidence"]:
            paragraph("Tài liệu liên quan", True)
        for i, d in enumerate(assessment["evidence"], 1):
            page = f" · trang {d['page_start']}" if d.get("page_start") else ""
            paragraph(f"[S{i}] {d['title']} · {d['source_name']}{page}   {d.get('source_url', '')}")
        doc.subset_fonts()
        return doc.tobytes(garbage=4, deflate=True)
