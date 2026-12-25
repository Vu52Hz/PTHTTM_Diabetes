"""Regression tests for installing research bundles on Windows."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.install_model import _commit


class ResearchInstallTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dest = Path(folder.name)
        self.stage = self.dest / "staging"
        self.bundle = "diabetes_research"
        self.tasks = {"brfss": ["diabetes_model.joblib", self.bundle]}
        (self.stage / self.bundle).mkdir(parents=True)
        (self.stage / "diabetes_model.joblib").write_bytes(b"new model")
        (self.stage / self.bundle / "residual.pt").write_bytes(b"new weights")
        (self.stage / self.bundle / "manifest.json").write_bytes(b"new manifest")

    def test_windows_denies_directory_rename_on_install_upgrade_and_removal(self):
        replace = os.replace

        def files_only(src, dst):
            if src.is_dir():
                raise PermissionError("WinError 5")
            replace(src, dst)

        with patch("scripts.install_model.os.replace", side_effect=files_only):
            self.assertIsNone(_commit(self.stage, self.dest, self.tasks))
            active = self.dest / self.bundle
            self.assertEqual((active / "residual.pt").read_bytes(), b"new weights")
            (self.stage / self.bundle / "manifest.json").write_bytes(b"updated manifest")
            backup = _commit(self.stage, self.dest, {"brfss": [self.bundle]})
            self.assertEqual((backup / self.bundle / "residual.pt").read_bytes(), b"new weights")
            self.assertEqual((backup / self.bundle / "manifest.json").read_bytes(), b"new manifest")
            self.assertEqual((active / "manifest.json").read_bytes(), b"updated manifest")
            self.assertFalse((active / "residual.pt").exists())
            # A later ZIP without a research bundle must not leave stale experiments.
            (self.stage / self.bundle).rmdir()
            backup = _commit(self.stage, self.dest, {"brfss": [self.bundle]})
            self.assertFalse(active.exists())
            self.assertEqual((backup / self.bundle / "manifest.json").read_bytes(), b"updated manifest")

    def test_locked_file_restores_all_previously_replaced_files(self):
        active = self.dest / self.bundle
        active.mkdir()
        (active / "manifest.json").write_bytes(b"old manifest")
        (active / "residual.pt").write_bytes(b"old weights")
        (active / "obsolete.pt").write_bytes(b"old optional weights")
        (self.dest / "diabetes_model.joblib").write_bytes(b"old model")
        replace = os.replace

        def lock_manifest(src, dst):
            if src == self.stage / self.bundle / "manifest.json":
                self.assertEqual((active / "residual.pt").read_bytes(), b"new weights")
                raise PermissionError("locked")
            replace(src, dst)

        with (
            patch("scripts.install_model.os.replace", side_effect=lock_manifest),
            self.assertRaises(PermissionError),
        ):
            _commit(self.stage, self.dest, self.tasks)
        self.assertEqual((self.dest / "diabetes_model.joblib").read_bytes(), b"old model")
        self.assertEqual((active / "manifest.json").read_bytes(), b"old manifest")
        self.assertEqual((active / "residual.pt").read_bytes(), b"old weights")
        self.assertEqual((active / "obsolete.pt").read_bytes(), b"old optional weights")

    def test_failure_in_later_task_rolls_back_new_research_folder(self):
        self.tasks["nhis"] = ["type_model.joblib"]
        (self.stage / "type_model.joblib").write_bytes(b"type")
        replace = os.replace

        def lock_nhis(src, dst):
            if dst == self.dest / "type_model.joblib":
                raise PermissionError("locked")
            replace(src, dst)

        with (
            patch("scripts.install_model.os.replace", side_effect=lock_nhis),
            self.assertRaises(PermissionError),
        ):
            _commit(self.stage, self.dest, self.tasks)
        self.assertFalse((self.dest / self.bundle).exists())
        self.assertFalse((self.dest / "diabetes_model.joblib").exists())
