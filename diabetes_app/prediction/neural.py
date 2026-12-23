"""Inference for the folded PyTorch MLPs exported by the two Colab notebooks."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np


class PortableMLP:
    def __init__(self, path: Path, meta):
        spec = meta["dl"]
        if spec["format"] != "folded_relu_v1":
            raise ValueError("Phiên bản mạng chưa hỗ trợ.")
        self.classes_ = np.array([0, 1, 2] if meta["task"] == "brfss" else [1, 2])
        dims = [len(meta["feature_columns"]), *spec["layers"], len(self.classes_)]
        self.temperature = float(spec["temperature"])
        if not (0 < self.temperature <= 100) or not 3 <= len(dims) <= 10:
            raise ValueError("Cấu hình mạng không hợp lệ.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError("Trọng số DL không khớp metadata.")
        with np.load(path, allow_pickle=False) as archive:

            def tensor(name, shape):
                value = archive[name]
                if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
                    raise ValueError(f"Tensor {name} không hợp lệ.")
                return value

            self.mean = tensor("mean", (dims[0],))
            self.scale = tensor("scale", (dims[0],))
            if (self.scale <= 0).any():
                raise ValueError("Độ lệch chuẩn không hợp lệ.")
            self.layers = [
                (tensor(f"W{i}", (b, a)), tensor(f"b{i}", (b,)))
                for i, (a, b) in enumerate(zip(dims, dims[1:]))
            ]
        if set(spec["class_threshold_factors"]) != {str(k) for k in self.classes_}:
            raise ValueError("Hệ số đầu ra DL không khớp.")
        if any(not 0 < float(v) < float("inf") for v in spec["class_threshold_factors"].values()):
            raise ValueError("Hệ số DL không hợp lệ.")

    def predict_proba(self, frame):
        z = (np.asarray(frame, dtype=float) - self.mean) / self.scale
        for i, (w, b) in enumerate(self.layers):
            z = z @ w.T + b
            if i + 1 < len(self.layers):
                z = np.maximum(z, 0)
        logits = z / self.temperature
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        return probs / probs.sum(axis=1, keepdims=True)


@lru_cache(maxsize=4)
def _load(path, modified, raw):
    import json

    return PortableMLP(path, json.loads(raw))


def neural_bundle(model_path, meta):
    if "dl" not in meta:
        raise ValueError("Chưa cài gói ML + DL từ Colab.")
    path = Path(model_path).with_name("diabetes_dl.npz" if meta["task"] == "brfss" else "type_dl.npz")
    import json

    model = _load(path, path.stat().st_mtime_ns, json.dumps(meta, sort_keys=True))
    return model, {
        **meta,
        **meta["dl"],
        "model_version": meta["model_version"] + "-dl-" + meta["dl"]["sha256"][:10],
    }
