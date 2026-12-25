"""Refresh only the synthetic policy benchmark, preserving other measurements."""

import json
from pathlib import Path

from diabetes_app.learning import experiment

if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs" / "evaluation.json"
    report = json.loads(path.read_text("utf8"))
    report["learning"] = experiment()
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf8")
