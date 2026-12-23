"""Exercise the exact notebook packaging cells using fixtures. No training, downloads or Colab."""

import ast
import hashlib
import json
import tempfile
import unittest
import zipfile
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import softmax

from diabetes_app import config
from diabetes_app.prediction import model_service
from scripts.install_model import install


class ExampleEstimator:
    def __init__(self, features, classes):
        self.feature_names_in_ = features
        self.classes_ = classes

    def predict_proba(self, rows):
        return np.full((len(rows), len(self.classes_)), 1 / len(self.classes_))


def export(path, folder):
    cells = json.loads(path.read_text("utf-8"))["cells"]
    code = ["".join(cell["source"]) for cell in cells]
    for c, src in zip(cells, code):
        if c["cell_type"] == "code" and "%pip" not in src:
            ast.parse(src)
    scope = {}
    exec(code[4], scope)
    task, stem, years, labels, features = (
        scope[k] for k in ("task", "stem", "years", "labels", "features")
    )
    classes = np.array(sorted(labels))
    n = len(features)
    k = len(classes)
    best = ExampleEstimator(features, classes)
    work = folder / "cache"
    work.mkdir()
    hashes = {}
    for y in years:
        file = work / f"{task}_{y}.zip"
        with zipfile.ZipFile(file, "w") as z:
            z.writestr("demo", "fixture")
        hashes[str(y)] = hashlib.sha256(file.read_bytes()).hexdigest()

    def frame(year, offset):
        d = pd.DataFrame(np.ones((k, n)), columns=features)
        return d.assign(target=classes, year=year, source_row=np.arange(k) + offset)

    train, cal, val, test = (frame(years[i], i * k) for i in range(4))
    dl_info = {"model": "example", "widths": [4], "temperature": 1.0}
    p = best.predict_proba(test)
    params = {
        "mean": np.zeros(n),
        "scale": np.ones(n),
        "W0": np.ones((4, n)),
        "b0": np.zeros(4),
        "W1": np.zeros((k, 4)),
        "b1": np.arange(k, dtype=float),
    }
    empty = pd.DataFrame({"test": [1]})
    dl_net = SimpleNamespace(cpu=lambda: SimpleNamespace(state_dict=lambda: {}))
    torch = SimpleNamespace(__version__="fixture", save=lambda obj, file: file.write_bytes(b"fixture"))
    import platform

    import joblib
    import sklearn

    scope.update(globals())
    scope.update(joblib=joblib, sklearn=sklearn, platform=platform)
    scope.update(locals())
    scope.update(
        SAVE_TO_DRIVE=False,
        comparison=empty,
        history_frame=empty,
        dl_trials=[empty],
        dl_runs=[],
        prediction_table=test,
        leaderboard=empty,
        all_groups=[],
        groups=[],
        cv=empty,
        stage_trials=empty,
        imp=SimpleNamespace(importances_mean=np.zeros(n), importances_std=np.zeros(n)),
        dl_factors=np.ones(k),
        factors=np.ones(k),
        missing=empty,
        metrics={"rows": k},
        margins={"ml": 0.1, "dl": 0.1},
        winner="demo",
        specs={"demo": ("tree", 2, 0)},
        SEED=42,
        use_calibration=False,
        scaler=SimpleNamespace(mean_=params["mean"], scale_=params["scale"]),
        pred=classes[p.argmax(1)],
        charts={str(i): b"fixture" for i in range(11)},
        cvdata=train,
        dl_probs=softmax(np.tile(params["b1"], (k, 1)), axis=1),
    )
    src = code[-3]
    exec(src[src.index("def forward_portable") : src.index("params = portable")], scope)
    with chdir(folder):
        exec(code[-1].split("if SAVE_TO_DRIVE:")[0], scope)
    archive = folder / f"{task}_models.zip"
    with zipfile.ZipFile(archive) as z:
        assert len([name for name in z.namelist() if name.startswith("data/raw/")]) == 4
        for key, d in zip(("train", "calibration", "validation", "test"), (train, cal, val, test)):
            with z.open(f"data/{key}.csv") as f:
                pd.testing.assert_frame_equal(pd.read_csv(f), d)
        assert f"{stem}_dl.pt" in z.namelist() and "results/test_scores.csv" in z.namelist()
    return archive, scope


class ExportTests(unittest.TestCase):
    def test_both_notebook_archives(self):
        notebooks = list((config.PROJECT_ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 2)
        for file in notebooks:
            with self.subTest(file=file.name), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                archive, s = export(file, folder)
                dest = folder / "models"
                self.assertEqual(install(archive, dest), s["task"])
                self.assertFalse((dest / "data").exists())
                self.assertFalse((dest / f"{s['stem']}_dl.pt").exists())
                model = dest / s["model_path"].name
                meta = dest / s["meta_path"].name
                for family in ("ml", "dl"):
                    result = model_service._predict(
                        s["test"].iloc[0].to_dict(), model, meta, s["task"], family
                    )
                    expected = s["p" if family == "ml" else "dl_probs"][0]
                    np.testing.assert_allclose(list(result["class_probabilities"].values()), expected)
                    self.assertEqual(result["needs_review"], family == "ml")
                (dest / s["weights_path"].name).write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    model_service.get_family(model, meta, s["task"], "dl")
