"""Load locally trusted Colab artifacts. Metadata is the contract for each task."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from .. import config
from .neural import neural_bundle
from .schema import TASKS

MODEL_PATH, MODEL_METADATA_PATH = config.MODEL_PATH, config.MODEL_METADATA_PATH


def load_metadata(metadata_path: Path = MODEL_METADATA_PATH) -> dict[str, Any]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Thiếu {metadata_path.name}. Cài ZIP bằng scripts.install_model.")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def _load_model(path: Path, modified: int, sha256: str):
    if sha256:
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != sha256:
                raise ValueError("Tệp model và metadata không cùng phiên bản.")
    return joblib.load(path)


def _bundle(path, meta_path, task):
    if not path.is_file():
        raise FileNotFoundError(
            f"Chưa có {path.name}. Cài {task}_models.zip bằng scripts.install_model."
        )
    meta = load_metadata(meta_path)
    if meta.get("task", "brfss") != task:
        raise ValueError("Sai loại model trong metadata.")
    version = meta.get("scikit_learn_version")
    if version != sklearn.__version__:
        raise RuntimeError(
            f"Model cần scikit-learn {version}, đang dùng {sklearn.__version__}. Hãy chạy bằng .venv312."
        )
    TASKS[task].validate(meta)
    cols = meta["feature_columns"]
    model = _load_model(path, path.stat().st_mtime_ns, meta.get("model_sha256", ""))
    if list(model.feature_names_in_) != cols or tuple(model.classes_) != TASKS[task].classes:
        raise ValueError("Nhãn hoặc thứ tự biến của model khác metadata.")
    return model, meta


def get_family(path, meta_path, task, family):
    if family == "ml":
        return _bundle(path, meta_path, task)
    if family != "dl":
        raise ValueError("Tên mô hình không hợp lệ.")
    meta = load_metadata(meta_path)
    if meta.get("task") != task:
        raise ValueError("Sai loại mô hình.")
    TASKS[task].validate(meta)
    return neural_bundle(path, meta)


def _predict(features, path, meta_path, task, family="ml"):
    model, meta = get_family(path, meta_path, task, family)
    cols = meta["feature_columns"]
    row = pd.DataFrame([[float(features[c]) for c in cols]], columns=cols)
    if not np.isfinite(row.values).all():
        raise ValueError("Giá trị không hữu hạn.")
    with threadpool_limits(limits=2):
        proba = model.predict_proba(row)[0]
    factors = meta.get("class_threshold_factors", {})
    classes = [int(x) for x in model.classes_]
    weights = np.array([float(factors.get(str(c), 1)) for c in classes])
    if (
        not np.isfinite(weights).all()
        or (weights <= 0).any()
        or (proba < 0).any()
        or not np.isclose(proba.sum(), 1)
    ):
        raise ValueError("Điểm hoặc hệ số quyết định không hợp lệ.")
    adjusted = proba / weights
    result = classes[int(np.argmax(adjusted))]
    ranking = np.sort(adjusted / adjusted.sum())
    gap = float(ranking[-1] - ranking[-2])
    margin = meta.get("review_margin")
    return {
        "family": family,
        "decision_gap": gap,
        "review_margin": margin,
        "needs_review": margin is not None and gap <= margin,
        "predicted_class": result,
        "predicted_label": meta["class_labels"][str(result)],
        "class_probabilities": dict(zip(classes, proba.tolist())),
        "model_name": meta["model_name"],
        "model_version": meta["model_version"],
        "target_column": meta["target_column"],
        "feature_columns": cols,
        "interpretation": meta["interpretation"],
        "factors": factors,
    }


def predict_health_category(
    features: dict[str, Any], model_path=MODEL_PATH, metadata_path=MODEL_METADATA_PATH, family="ml"
):
    result = _predict(features, model_path, metadata_path, "brfss", family)
    result["screening_score"] = 1.0 - result["class_probabilities"][0]
    return result


def type_features(features, info):
    # Keep type inference separate from population screening. Never override a known type.
    if not info.get("request_type_model"):
        return None
    if (
        info.get("already_diagnosed") is not True
        or info.get("pregnant") is not False
        or info.get("known_diabetes_type", "Chưa rõ") != "Chưa rõ"
        or info.get("diagnosed_during_pregnancy") is True
    ):
        raise ValueError(
            "Chỉ chạy thử NHIS cho người lớn đã được chẩn đoán, chưa rõ type, ngoài bối cảnh thai kỳ."
        )
    age, onset = info.get("age_years"), info.get("age_at_diagnosis")
    if age is None or onset is None or not (18 <= age <= 120 and 1 <= onset <= age):
        raise ValueError("Cần tuổi hiện tại và tuổi chẩn đoán hợp lệ để chạy NHIS.")
    if int(features["Age"]) != min(13, 1 if age < 25 else 2 + (age - 25) // 5):
        raise ValueError("Tuổi hiện tại không khớp nhóm tuổi khảo sát.")
    return dict(
        AgeYears=min(85, age),
        AgeAtDiagnosis=min(85, onset),
        BMIGroup=1 + sum(float(features["BMI"]) >= k for k in (18.5, 25, 30)),
        Sex=features["Sex"],
        HighBP=features["HighBP"],
        HighChol=features["HighChol"],
    )


def predict_diabetes_type(features, info, family="ml"):
    row = type_features(features, info)
    if row is None:
        return None
    return _predict(row, config.TYPE_MODEL_PATH, config.TYPE_METADATA_PATH, "nhis", family)


def nhanes_features(features, clinical, info):
    """Map the questionnaire to the 8 columns of notebook 03, never the measured target."""
    if not info.get("request_nhanes_model"):
        return None
    if clinical.get("a1c_percent") is not None:
        raise ValueError("Đã có HbA1c đo được. Hệ thống ưu tiên đối chiếu xét nghiệm và bỏ qua NHANES.")
    if clinical.get("pregnant") is not False:
        raise ValueError("NHANES chỉ chạy khi xác nhận hiện không mang thai.")
    if (
        info.get("already_diagnosed") is not False
        or info.get("known_diabetes_type", "Chưa rõ") != "Chưa rõ"
        or info.get("age_at_diagnosis") is not None
        or info.get("bmi_at_diagnosis") is not None
        or info.get("diagnosed_during_pregnancy") is True
        or info.get("request_type_model")
    ):
        raise ValueError("NHANES cần xác nhận chưa được chẩn đoán đái tháo đường và không chọn NHIS.")
    age = info.get("age_years")
    if type(age) is not int or not 20 <= age <= 120:
        raise ValueError("NHANES yêu cầu tuổi hiện tại từ 20 trở lên.")
    if features.get("Age") != min(13, 1 if age < 25 else 2 + (age - 25) // 5):
        raise ValueError("Tuổi hiện tại không khớp nhóm tuổi khảo sát.")
    waist, hdl, total = (clinical.get(k) for k in ("waist_cm", "hdl_mg_dl", "total_cholesterol_mg_dl"))
    if any(v is None or not np.isfinite(v) or v <= 0 for v in (waist, hdl, total)):
        raise ValueError("NHANES cần vòng eo (cm), HDL và cholesterol toàn phần (mg/dL).")
    if hdl > total:
        raise ValueError("Kiểm tra lại số đo và đơn vị. HDL đang lớn hơn cholesterol toàn phần.")
    return {
        "Age": min(age, 80),
        "Sex": features["Sex"],
        "BMI": features["BMI"],
        "Waist": waist,
        "Smoker": features["Smoker"],
        "HighBP": features["HighBP"],
        "HDL": hdl,
        "Cholesterol": total,
    }


def predict_nhanes(row, family="ml"):
    return _predict(row, config.NHANES_MODEL_PATH, config.NHANES_METADATA_PATH, "nhanes", family)


def explain_screening(features, permutations=32, family="ml"):
    """Monte Carlo Shapley values for P(1)+P(2) with a single explicit reference."""
    model, meta = get_family(MODEL_PATH, MODEL_METADATA_PATH, "brfss", family)
    cols = meta["feature_columns"]
    ref = meta.get("reference") or dict.fromkeys(cols, 0)
    if "reference" not in meta:
        ref.update(
            BMI=25,
            Age=6,
            Education=4,
            Income=4,
            GenHlth=3,
            PhysActivity=1,
            AnyHealthcare=1,
            CholCheck=1,
            Fruits=1,
            Veggies=1,
        )
    base = np.array([ref[k] for k in cols], dtype=float)
    point = np.array([features[k] for k in cols], dtype=float)
    rng = np.random.default_rng(42)
    orders = [rng.permutation(len(cols)) for _ in range(permutations)]
    rows = [base.copy()]
    for order in orders:
        curr = base.copy()
        for i in order:
            curr[i] = point[i]
            rows.append(curr.copy())
    with threadpool_limits(limits=2):
        values = 1 - model.predict_proba(pd.DataFrame(rows, columns=cols))[:, 0]
    contributions = np.zeros(len(cols))
    for order, path in zip(orders, values[1:].reshape(permutations, -1)):
        contributions[order] += np.diff(path, prepend=values[0]) / permutations
    return {
        "baseline": float(values[0]),
        "reference": {c: ref[c] for c in cols},
        "effects": dict(sorted(zip(cols, contributions.tolist()), key=lambda pair: -abs(pair[1]))),
    }
