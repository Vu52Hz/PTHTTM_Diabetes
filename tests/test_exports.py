"""Exercise the exact notebook packaging cells using fixtures. No training, downloads or Colab."""

import ast
import hashlib
import json
import os
import tempfile
import unittest
import zipfile
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import softmax

from diabetes_app import config
from diabetes_app.prediction import model_service
from diabetes_app.prediction.experiments import compare_experiments
from scripts.install_model import install, install_many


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
    if task == "nhis":
        source = work / "brfss_2023.zip"
        source.write_bytes(file.read_bytes())
        hashes["brfss_external"] = hashes[str(years[-1])]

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
        detail_tables={"fixture": empty},
        audit={},
        research_models={"ml": best},
        dl_checkpoints={},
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
        charts={str(i): b"fixture" for i in range(16)},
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
    def test_batch_dry_run_conflict_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archives = []
            for book in sorted((config.PROJECT_ROOT / "notebooks").glob("*.ipynb")):
                folder = root / book.stem
                folder.mkdir()
                archive, _ = export(book, folder)
                archives.append(archive)
            dest = root / "models"
            tasks, backup = install_many(archives, dest, check_only=True)
            self.assertEqual(tasks, ["brfss", "nhis", "nhanes"])
            self.assertIsNone(backup)
            self.assertFalse(dest.exists())
            dest.mkdir()
            old = dest / "diabetes_model.joblib"
            old.write_bytes(b"original")
            with self.assertRaises(ValueError):
                install_many(archives + [archives[0]], dest)
            self.assertEqual(list(dest.iterdir()), [old])
            replace = os.replace

            def simulate_lock(src, dst):
                if dst == dest / "nhanes_model.joblib":
                    raise PermissionError("locked")
                replace(src, dst)

            with (
                patch("scripts.install_model.os.replace", side_effect=simulate_lock),
                self.assertRaises(PermissionError),
            ):
                install_many(archives, dest)
            self.assertEqual(old.read_bytes(), b"original")
            self.assertFalse((dest / "type_model.joblib").exists())
            self.assertFalse((dest / "nhanes_dl.npz").exists())
            tasks, backup = install_many(archives, dest)
            self.assertEqual((backup / old.name).read_bytes(), b"original")
            self.assertTrue((dest / "nhanes_dl.npz").exists())

    def test_nhanes_weighted_predictions_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = config.PROJECT_ROOT / "notebooks/03_nhanes_screening.ipynb"
            archive, scope = export(file, root)
            dest = root / "models"
            with zipfile.ZipFile(archive) as zipped, zipfile.ZipFile(root / "mix.zip", "w") as mixed:
                for name in zipped.namelist():
                    if name != "nhanes_evaluation.json":
                        mixed.writestr(name, zipped.read(name))
                mixed.writestr(
                    "nhanes_evaluation.json",
                    json.dumps(
                        {
                            "classes": [0, 1],
                            "families": {"weighted": {"factors": [1.0, 0.6]}},
                            "experiments": {
                                "classes": [0, 1],
                                "columns": config.NHANES_FEATURES,
                                "ml_weight": 0.25,
                            },
                        }
                    ),
                )
            install(root / "mix.zip", dest)
            pair = {
                "ml": {"class_probabilities": {0: 1, 1: 0}},
                "dl": {"class_probabilities": {0: 0, 1: 1}},
            }
            meta, model = dest / "nhanes_metadata.json", dest / "nhanes_model.joblib"
            with (
                patch.object(config, "NHANES_MODEL_PATH", model),
                patch.object(config, "NHANES_METADATA_PATH", meta),
            ):
                results, notes = compare_experiments("nhanes", scope["test"].iloc[0], pair)
                self.assertFalse(notes)
                self.assertEqual(results["weighted"]["class_probabilities"], {0: 0.25, 1: 0.75})
            data = json.loads(meta.read_text("utf8"))
            data["feature_columns"][0] = "LBXGH"
            meta.write_text(json.dumps(data), encoding="utf8")
            for family in ("ml", "dl"):
                with self.assertRaises(ValueError):
                    model_service.get_family(model, meta, "nhanes", family)

    def test_threshold_classes_on_fixtures(self):
        from itertools import product

        for path in (config.PROJECT_ROOT / "notebooks").glob("*.ipynb"):
            cells = ["".join(c["source"]) for c in json.loads(path.read_text("utf8"))["cells"]]
            scope = {"np": np, "pd": pd, "product": product}
            exec(cells[4], scope)
            classes = np.array(sorted(scope["labels"]))
            scope["classes"] = classes
            tree = ast.parse(cells[10])
            tree.body = [
                n
                for n in tree.body
                if (isinstance(n, ast.FunctionDef) and n.name == "tune")
                or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "grid")
            ]
            exec(compile(tree, path.name, "exec"), scope)
            result = scope["tune"]("fixture", np.eye(len(classes)), "research", classes)
            self.assertTrue((result.macro_f1 == 1).all())
            self.assertTrue((result.recall_1 == 1).all())

    def test_optional_prediabetes_module_is_not_a_feature(self):
        import shutil

        path = config.PROJECT_ROOT / "notebooks/01_brfss_diabetes.ipynb"
        cells = json.loads(path.read_text("utf8"))["cells"]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            archive = work / "tiny.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("fake.xpt ", b"")

            def read(_, usecols):
                frame = pd.DataFrame(1.0, index=range(6), columns=usecols)
                frame["DIABETE4"] = [3, 3, 4, 1, 3, 2]
                frame["PREDIAB2"] = [1, 3, 1, np.nan, np.nan, 1]
                frame["_BMI5"] = 2300
                return frame, None

            scope = dict(
                work=work,
                shutil=shutil,
                zipfile=zipfile,
                pd=pd,
                pyreadstat=SimpleNamespace(read_xport=read),
            )
            exec("".join(cells[4]["source"]), scope)
            original = scope["clean"](2023, archive)
            self.assertEqual(original.target.tolist(), [0, 0, 1, 2, 0, 0])
            self.assertEqual(original.columns.tolist(), scope["features"] + ["target"])
            paired = scope["aux"][2023]
            self.assertEqual(paired.target_v2.iloc[:4].tolist(), [1, 0, 1, 2])
            self.assertTrue(paired.target_v2.iloc[4:].isna().all())

    def test_three_notebook_archives(self):
        notebooks = list((config.PROJECT_ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 3)
        for file in notebooks:
            with self.subTest(file=file.name), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                archive, s = export(file, folder)
                dest = folder / "models"
                with zipfile.ZipFile(archive) as zipped:
                    self.assertIn("results/fixture.csv", zipped.namelist())
                    self.assertIn("research/ml.joblib", zipped.namelist())
                    if s["task"] == "nhis":
                        self.assertIn("data/external/brfss_2023.zip", zipped.namelist())
                    if s["task"] == "nhanes":
                        self.assertIn("nhanes_metadata.json", zipped.namelist())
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
                    self.assertEqual(list(result["class_probabilities"]), list(s["classes"]))
                    np.testing.assert_allclose(list(result["class_probabilities"].values()), expected)
                    self.assertEqual(result["needs_review"], family == "ml")
                (dest / s["weights_path"].name).write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    model_service.get_family(model, meta, s["task"], "dl")
