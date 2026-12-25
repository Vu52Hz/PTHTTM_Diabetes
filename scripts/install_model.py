"""Install trusted Colab exports as one batch, with a dry run and one backup."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import sklearn

from diabetes_app import config
from diabetes_app.prediction.experiments import research_files
from diabetes_app.prediction.model_service import _predict
from diabetes_app.prediction.neural import PortableMLP
from diabetes_app.prediction.schema import TASKS


def _copy(z, name, target):
    if z.namelist().count(name) != 1:
        raise ValueError(f"Thiếu hoặc trùng tệp {name}.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with z.open(name) as source, target.open("wb") as output:
        shutil.copyfileobj(source, output)
    with target.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _stage(z, root, tasks):
    # Never extract arbitrary names, raw survey data or Python source from a ZIP.
    candidates = [key for key, spec in TASKS.items() if spec.metadata in z.namelist()]
    if len(candidates) != 1:
        raise ValueError("ZIP cần đúng một metadata BRFSS, NHIS hoặc NHANES ở cấp gốc.")
    task = candidates[0]
    if task in tasks:
        raise ValueError(f"Đã chọn hai ZIP cùng bài toán {task.upper()}.")
    spec = TASKS[task]
    stem = spec.stem
    meta_path = root / spec.metadata
    _copy(z, spec.metadata, meta_path)
    meta = json.loads(meta_path.read_text("utf8"))
    if meta["task"] != task or meta["scikit_learn_version"] != sklearn.__version__:
        raise ValueError(
            f"Sai bài toán hoặc phiên bản scikit-learn. Máy đang dùng {sklearn.__version__}."
        )
    spec.validate(meta)
    model = f"{stem}_model.joblib"
    if _copy(z, model, root / model) != meta["model_sha256"]:
        raise ValueError("Model không khớp mã SHA-256 trong metadata.")
    dl = f"{stem}_dl.npz"
    if "dl" in meta:
        _copy(z, dl, root / dl)
        PortableMLP(root / dl, meta)
    # Test the actual estimator, including the column order, against the training reference.
    if "reference" in meta:
        for family in ("ml", "dl") if "dl" in meta else ("ml",):
            _predict(meta["reference"], root / model, meta_path, task, family)

    reports = [
        f"{stem}_{suffix}" for suffix in ("evaluation.json", "cv.csv", "validation.csv", "subgroups.csv")
    ]
    for name in reports:
        if name in z.namelist():
            _copy(z, name, root / name)
    research = f"{stem}_research"
    report_path = root / reports[0]
    if report_path.exists():
        report = json.loads(report_path.read_text("utf8"))
        if report.get("classes", list(spec.classes)) != list(spec.classes):
            raise ValueError("Báo cáo sai thứ tự nhãn.")
        experiments = report.get("experiments", {})
        if experiments and "dl" in meta:
            if experiments.get("columns") != meta["feature_columns"] or experiments.get(
                "classes"
            ) != list(spec.classes):
                raise ValueError("Các thí nghiệm không khớp mô hình chính.")
            bundle = root / research
            bundle.mkdir()
            hashes = {}
            for name in sorted(research_files(task)):
                if "research/" + name in z.namelist():
                    hashes[name] = _copy(z, "research/" + name, bundle / name)
            manifest = {
                "model": meta["model_sha256"],
                "dl": meta["dl"]["sha256"],
                "files": hashes,
                "ml_weight": experiments["ml_weight"],
                "factors": {
                    k: row["factors"] for k, row in report["families"].items() if k not in ("ml", "dl")
                },
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    # Include old optional files in the backup even when absent in the new export.
    tasks[task] = [model, spec.metadata, dl, *reports, research]


def _move_file(source: Path, target: Path, undo: ExitStack):
    os.replace(source, target)
    undo.callback(os.replace, target, source)


def _publish(source: Path, target: Path, backup: Path, undo: ExitStack):
    # Windows may deny renaming a populated directory even when moving its files is allowed.
    # Never traverse links in an existing installation when moving the old files.
    if target.is_symlink() or target.is_junction():
        raise OSError(f"Không thể cài qua liên kết: {target}")
    if source.is_dir() or target.is_dir():
        if not target.exists():
            target.mkdir()
            undo.callback(target.rmdir)
        names = {p.name for p in target.iterdir()}
        if source.exists():
            names.update(p.name for p in source.iterdir())
        # Make the manifest available only after its weights are in place.
        for name in sorted(names, key=lambda n: (n == "manifest.json", n)):
            _publish(source / name, target / name, backup / name, undo)
        if not source.exists():
            target.rmdir()
            undo.callback(target.mkdir)
        return

    if target.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        _move_file(target, backup, undo)
    if source.exists():
        _move_file(source, target, undo)


def _commit(root, dest, tasks):
    backup = dest / "backups" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    with ExitStack() as undo:
        for names in tasks.values():
            for name in names:
                _publish(root / name, dest / name, backup / name, undo)
        undo.pop_all()
    return backup if backup.exists() else None


def install_many(archives, dest: Path, *, check_only=False):
    tasks = {}
    if not check_only:
        dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=None if check_only else dest) as folder:
        root = Path(folder)
        for archive in archives:
            with zipfile.ZipFile(archive) as z:
                _stage(z, root, tasks)
        backup = None if check_only else _commit(root, dest, tasks)
    return list(tasks), backup


def install(archive: Path, dest: Path) -> str:
    return install_many([archive], dest)[0][0]


def main():
    # Redirected Windows consoles may default to a code page without Vietnamese.
    if os.name == "nt":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Chỉ dùng ZIP Colab tin cậy. Dừng Streamlit và API trước khi cài."
    )
    parser.add_argument("zip", nargs="+", type=Path, help="Một hoặc nhiều ZIP, mỗi bài toán một gói.")
    parser.add_argument("--check", action="store_true", help="Kiểm tra trong thư mục tạm, không cài.")
    args = parser.parse_args()
    try:
        tasks, backup = install_many(args.zip, config.PROJECT_ROOT / "models", check_only=args.check)
    except PermissionError as exc:
        parser.exit(
            1,
            f"Không thể truy cập tệp hoặc thư mục: {exc}\n"
            "Hãy dừng Streamlit và API, đóng tệp đang mở, kiểm tra quyền đọc ZIP và ghi vào models/ rồi thử lại.\n",
        )
    except Exception as exc:
        parser.exit(1, f"Không thể xử lý ZIP ({type(exc).__name__}) · {exc}\n")
    print("Đã kiểm tra" if args.check else "Đã cài vào models/", ", ".join(t.upper() for t in tasks))
    if backup:
        print("Đã sao lưu tại", backup)
    if not args.check:
        print("Khởi động lại Streamlit và API nếu đang sử dụng.")


if __name__ == "__main__":
    main()
