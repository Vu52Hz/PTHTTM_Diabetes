"""Isolated comparisons for the extra families evaluated on the notebooks' main test set."""

import json
import pickle
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .model_service import _load_model, get_family
from .schema import TASKS, model_paths

NAMES = {
    "vote": "Soft Voting",
    "weighted": "Weighted Ensemble",
    "stack": "Stacking",
    "residual": "Residual MLP",
    "ft_small": "FT-Transformer thu gọn",
    "tabnet": "TabNet",
    "two_stage": "Logistic hai tầng",
    "hierarchical": "HistGB hai tầng",
    "ovr": "One-vs-Rest",
    "nhis_common": "NHIS cùng bộ biến",
    "pooled_common": "NHIS + BRFSS",
    "pooled_derived": "NHIS + BRFSS mở rộng",
    "nhis_no_onset": "NHIS bỏ tuổi chẩn đoán",
    "no_lab": "HistGB không dùng lipid",
    "with_lab": "HistGB có lipid",
}
NETWORKS = {"residual": "residual.pt", "ft_small": "ft_small.pt", "tabnet": "tabnet.zip"}
AUXILIARY = {
    "brfss": ("binary", "gate2", "logit_gate", "logit_stage", "ovr"),
    "nhis": ("nhis_common", "pooled_common", "pooled_derived", "nhis_no_onset"),
    "nhanes": ("no_lab", "with_lab"),
}


def research_files(task):
    return set(NETWORKS.values()) | {name + ".joblib" for name in ("stacker", *AUXILIARY[task])}


@lru_cache(maxsize=9)
def _network(name, path, modified, digest, inputs, outputs):
    from .research_nets import load_network

    return load_network(name, path, digest, inputs, outputs)


def compare_experiments(task, row, pair):
    """Return research scores only. They never feed the clinical rules or BRFSS explanation."""
    path, meta_path = model_paths()[task]
    schema = TASKS[task]
    root = path.with_name(schema.stem + "_research")
    manifest = root / "manifest.json"
    if not manifest.exists():
        return {}, [f"{task.upper()} chưa có gói thí nghiệm. Hãy cài ZIP mới."]
    bundle = json.loads(manifest.read_text("utf8"))
    mlp, meta = get_family(path, meta_path, task, "dl")
    if bundle["model"] != meta["model_sha256"] or bundle["dl"] != meta["dl"]["sha256"]:
        raise ValueError("Thí nghiệm và cặp mô hình chính khác phiên bản.")
    classes = schema.classes
    x = pd.DataFrame(
        [[row[k] for k in meta["feature_columns"]]], columns=meta["feature_columns"], dtype=float
    )
    a, b = (np.array([pair[f]["class_probabilities"][c] for c in classes]) for f in ("ml", "dl"))

    def estimator(key):
        filename = key + ".joblib"
        if filename not in research_files(task):
            raise ValueError("Tên mô hình không được hỗ trợ.")
        file = root / filename
        return _load_model(file, file.stat().st_mtime_ns, bundle["files"][filename])

    def scores(key):
        if key == "stack":
            return estimator("stacker").predict_proba(np.concatenate((a, b))[None, :])[0]
        if key in ("vote", "weighted"):
            weight = 0.5 if key == "vote" else float(bundle["ml_weight"])
            if not 0 <= weight <= 1:
                raise ValueError("Trọng số tổ hợp không hợp lệ.")
            return weight * a + (1 - weight) * b
        if key in NETWORKS:
            filename = NETWORKS[key]
            file = root / filename
            model = _network(
                key, file, file.stat().st_mtime_ns, bundle["files"][filename], x.shape[1], len(classes)
            )
            z = (x.to_numpy() - mlp.mean) / mlp.scale
            return model(z.astype(np.float32))[0]
        if key in ("two_stage", "hierarchical") and task == "brfss":
            gate, stage = ("logit_gate", "logit_stage") if key == "two_stage" else ("binary", "gate2")
            positive = estimator(gate).predict_proba(x)[0, 1]
            conditional = estimator(stage).predict_proba(x)[0, 1]
            return np.array([1 - positive, positive * (1 - conditional), positive * conditional])
        model = estimator(key)
        frame = x.copy()
        if task == "nhis":
            frame["AgeYears"] = frame.AgeYears.clip(upper=80)
            frame["AgeAtDiagnosis"] = frame.AgeAtDiagnosis.clip(upper=80)
            frame["Duration"] = frame.AgeYears - frame.AgeAtDiagnosis
            frame["OnsetBMI"] = frame.AgeAtDiagnosis * frame.BMIGroup
        if tuple(model.classes_) != classes:
            raise ValueError("Nhãn mô hình thí nghiệm không khớp.")
        return model.predict_proba(frame[list(model.feature_names_in_)])[0]

    results, missing = {}, []
    with threadpool_limits(limits=2):
        for key, values in bundle["factors"].items():
            if key not in NAMES:
                continue
            try:
                probs = np.asarray(scores(key), dtype=float)
                factors = np.asarray(values, dtype=float)
                if (
                    probs.shape != (len(classes),)
                    or factors.shape != probs.shape
                    or not np.isfinite(factors).all()
                    or (factors <= 0).any()
                    or not np.isclose(probs.sum(), 1)
                    or (probs < 0).any()
                ):
                    raise ValueError("Điểm không hợp lệ.")
                label = classes[int(np.argmax(probs / factors))]
                results[key] = {
                    "model_name": NAMES[key],
                    "predicted_class": label,
                    "predicted_label": meta["class_labels"][str(label)],
                    "class_probabilities": dict(zip(classes, probs.tolist())),
                }
            except (
                pickle.UnpicklingError,
                zipfile.BadZipFile,
                EOFError,
                ImportError,
                OSError,
                ValueError,
                KeyError,
                RuntimeError,
                AttributeError,
                TypeError,
                IndexError,
            ):
                missing.append(NAMES[key])
    warnings = []
    if missing:
        warnings.append(
            f"{task.upper()} chưa chạy được "
            + ", ".join(missing)
            + ". Kiểm tra ZIP và thư viện trong requirements-research.txt."
        )
    return results, warnings
