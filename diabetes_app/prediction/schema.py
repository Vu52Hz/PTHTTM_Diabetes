"""Shared input and class order for the three independent Colab exports."""

from dataclasses import dataclass

from .. import config


@dataclass(frozen=True)
class Schema:
    stem: str
    metadata: str
    target: str
    classes: tuple[int, ...]
    features: tuple[str, ...] = ()

    def validate(self, meta):
        if meta.get("target_column") != self.target:
            raise ValueError(f"Sai biến mục tiêu, cần {self.target}.")
        cols = meta.get("feature_columns")
        if not isinstance(cols, list) or not cols or not all(isinstance(c, str) for c in cols):
            raise ValueError("Thiếu danh sách biến đầu vào.")
        if self.features:
            valid = tuple(cols) == self.features
        else:
            # Older BRFSS exports use the full questionnaire, newer ones use a subset.
            valid = len(set(cols)) == len(cols) and set(cols) <= set(config.MODEL_FEATURES)
        if not valid:
            raise ValueError("Tên hoặc thứ tự các biến không tương thích.")
        for name in ("class_labels", "class_threshold_factors"):
            if name in meta and set(meta[name]) != set(map(str, self.classes)):
                raise ValueError("Nhãn hoặc hệ số chọn lớp không khớp bài toán.")


TASKS = {
    "brfss": Schema("diabetes", "model_metadata.json", "Diabetes_012", (0, 1, 2)),
    "nhis": Schema("type", "type_metadata.json", "DIBTYPE_A", (1, 2), tuple(config.TYPE_FEATURES)),
    "nhanes": Schema(
        "nhanes", "nhanes_metadata.json", "LBXGH_ge_5.7", (0, 1), tuple(config.NHANES_FEATURES)
    ),
}


def model_paths():
    return {
        "brfss": (config.MODEL_PATH, config.MODEL_METADATA_PATH),
        "nhis": (config.TYPE_MODEL_PATH, config.TYPE_METADATA_PATH),
        "nhanes": (config.NHANES_MODEL_PATH, config.NHANES_METADATA_PATH),
    }


def models_present():
    return {task: model.is_file() and meta.is_file() for task, (model, meta) in model_paths().items()}
