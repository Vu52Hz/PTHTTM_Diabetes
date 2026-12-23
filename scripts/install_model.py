"""Install one self-trained Colab ZIP after integrity checks, retaining the previous model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import sklearn

from diabetes_app import config
from diabetes_app.prediction.neural import PortableMLP


def install(archive: Path, dest: Path) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=dest) as scratch:
        stage = Path(scratch)
        candidates = [
            name for name in z.namelist() if name in ("model_metadata.json", "type_metadata.json")
        ]
        if len(candidates) != 1:
            raise ValueError("Gói ZIP cần đúng một tệp metadata ở cấp gốc.")
        metadata = candidates[0]
        is_type = metadata == "type_metadata.json"
        task = "nhis" if is_type else "brfss"
        stem = "type" if is_type else "diabetes"
        model = f"{stem}_model.joblib"
        meta = json.loads(z.read(metadata))
        if meta["task"] != task or meta["scikit_learn_version"] != sklearn.__version__:
            raise ValueError("Sai loại mô hình hoặc phiên bản scikit-learn.")
        if meta["target_column"] != ("DIBTYPE_A" if is_type else "Diabetes_012"):
            raise ValueError("Sai biến mục tiêu.")
        cols = meta["feature_columns"]
        if (
            not cols
            or len(set(cols)) != len(cols)
            or (cols != config.TYPE_FEATURES if is_type else not set(cols) <= set(config.MODEL_FEATURES))
        ):
            raise ValueError("Danh sách biến không tương thích.")
        allowed = [
            model,
            metadata,
            f"{stem}_evaluation.json",
            f"{stem}_cv.csv",
            f"{stem}_validation.csv",
            f"{stem}_subgroups.csv",
        ]
        if "dl" in meta:
            allowed.append(f"{stem}_dl.npz")
        if model not in z.namelist() or ("dl" in meta and f"{stem}_dl.npz" not in z.namelist()):
            raise ValueError("Thiếu tệp trọng số trong ZIP.")
        names = [name for name in allowed if name in z.namelist()]
        for name in names:
            if z.namelist().count(name) != 1:
                raise ValueError("Gói chứa tệp trùng tên.")
            with z.open(name) as source, (stage / name).open("wb") as target:
                shutil.copyfileobj(source, target)
        with (stage / model).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != meta["model_sha256"]:
                raise ValueError("Model không khớp mã SHA-256 trong metadata.")
        if "dl" in meta:
            PortableMLP(stage / f"{stem}_dl.npz", meta)
        backup = dest / "backups" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        for name in names:
            if (dest / name).exists():
                backup.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest / name, backup / name)
        replaced = []
        try:
            for name in names:
                os.replace(stage / name, dest / name)
                replaced.append(name)
        except OSError:
            for name in reversed(replaced):
                if (backup / name).exists():
                    shutil.copy2(backup / name, dest / name)
                else:
                    (dest / name).unlink()
            raise
    return task


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chỉ dùng ZIP đã tự tạo trong Colab. Dừng ứng dụng trước khi thay model."
    )
    parser.add_argument("zip", type=Path)
    args = parser.parse_args()
    print(
        "Đã cài",
        install(args.zip, config.PROJECT_ROOT / "models"),
        "vào models/. Hãy khởi động lại ứng dụng.",
    )
