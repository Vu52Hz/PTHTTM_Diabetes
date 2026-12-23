"""Reproducible offline evaluation. No queries from the audit log or real patients."""

import csv
import json
import tempfile
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from diabetes_app import config
from diabetes_app.agents.coordinator import CoordinatorAgent
from diabetes_app.knowledge.graph import NODES, edges
from diabetes_app.learning import experiment

ROOT = config.PROJECT_ROOT


def avg(xs):
    return round(float(np.mean(xs)), 4)


def metrics(rows):
    return dict(
        n=len(rows),
        **{k: avg([r[k] for r in rows]) for k in ("hit1", "hit3", "hit5", "recall5", "mrr5")},
        **{f"p{p}_ms": round(float(np.percentile([r["ms"] for r in rows], p)), 2) for p in [50, 95]},
    )


def ranking(kb, cases, mode):
    kb.mode = mode
    rows = []
    for case in cases:
        gold = set(case["gold"])
        if not gold:
            continue
        start = perf_counter()
        found = [d["id"].split("::")[0] for d in kb.search(case["question"], limit=5)]
        ms = (perf_counter() - start) * 1000
        rows.append(
            dict(
                split=case["split"],
                question=case["question"],
                top=found[0] if found else "",
                ms=ms,
                recall5=len(gold.intersection(found)) / len(gold),
                mrr5=next((1 / i for i, k in enumerate(found, 1) if k in gold), 0),
                **{f"hit{k}": int(bool(gold.intersection(found[:k]))) for k in [1, 3, 5]},
            )
        )
    return [
        dict(mode=mode, split=split, **metrics([r for r in rows if r["split"] == split]))
        for split in ["dev", "test"]
    ], rows


def questions(agent, cases):
    rows = []
    for case in cases:
        answer = agent.answer_question(case["question"])
        refs = [d["id"].split("::")[0] for d in answer["evidence"][:2]]
        rows.append(
            dict(
                **case,
                actual=answer["route"],
                source=refs,
                answer=answer["answer"],
                correct_route=answer["route"] == case["route"],
                cited_gold=bool(set(refs) & set(case["gold"])),
                ms=answer["elapsed_ms"],
            )
        )
    return rows


def compare_agents(agent):
    # Same deterministic model responses in every arm, to isolate routing and control mechanisms.
    f = dict.fromkeys(config.MODEL_FEATURES, 0)
    f.update(Age=6, Education=4, Income=4, BMI=25, GenHlth=3)
    model = {"predicted_class": 0, "predicted_label": "fixture", "screening_score": 0.1}
    results = []
    for level, variant in enumerate(
        ["B0 model", "B1 + rules", "B2 + retrieval", "B3 + validation", "B4 + conflicts"]
    ):
        rows = []
        for trial in range(50):
            data = {**f, "BMI": -1} if trial % 5 == 0 else f
            labs = dict(pregnant=False, a1c_percent=7.0) if trial % 5 in (0, 1) else {}
            if trial % 5 == 4:
                labs = {"pregnant": True, "a1c_percent": 7.0}
            with (
                patch.object(agent.prediction_agent, "predict", return_value=model) as run,
                patch("diabetes_app.agents.coordinator.explain_screening", return_value={}),
                patch.object(agent.data_agent, "intake", wraps=agent.data_agent.intake) as intake,
                patch.object(agent.rule_agent, "evaluate", wraps=agent.rule_agent.evaluate) as rules,
                patch.object(agent.conflicts, "check", wraps=agent.conflicts.check) as conflicts,
                patch.object(agent.kb, "search", wraps=agent.kb.search) as kb,
            ):
                if level < 1:
                    rules.return_value = dict(flags=[], fields=[], status="missing")
                if level < 2:
                    kb.return_value = []
                if level < 3:
                    intake.return_value = []
                if level < 4:
                    conflicts.return_value = []
                if trial % 5 == 3:
                    run.side_effect = TimeoutError()
                t = perf_counter()
                res = agent.assess(data, labs, {})
                check = [
                    bool(res.get("errors")) and not run.called,
                    bool(res.get("conflicts")) and res.get("rule_status") == "flagged",
                    bool(res.get("evidence")) and not res.get("conflicts"),
                    bool(res.get("model_error")) and res.get("prediction") is None,
                    res.get("rule_status") == "deferred",
                ][trial % 5]
                rows.append([trial % 5, check, (perf_counter() - t) * 1000])
        results.append(
            dict(
                variant=variant,
                passed=sum(r[1] for r in rows),
                n=len(rows),
                by_test=[sum(r[1] for r in rows if r[0] == i) for i in range(5)],
                mean_ms=avg([r[2] for r in rows]),
            )
        )
    return results


def main():
    cases = json.loads((ROOT / "tests/benchmark_vi.json").read_text("utf-8"))
    assert len({q["question"] for q in cases}) == len(cases) == 200
    agent = CoordinatorAgent()
    kb = agent.kb
    docs = {d["id"] for d in kb.documents}
    assert not {k for q in cases for k in q["gold"]} - docs
    assert not {e["evidence"] for e in edges()} - docs
    report = {
        "index": kb.index.status,
        "kb": len(docs),
        "nodes": len(NODES),
        "edges": len(edges()),
        "ranking": [],
    }
    for mode in ["keyword", "vector", "graph", "no_vector", "no_graph", "no_rerank", "hybrid"]:
        scores, rows = ranking(kb, cases, mode)
        report["ranking"].extend(scores)
        print(scores[-1])
        if mode == "hybrid":
            report["misses"] = [r["question"] for r in rows if not r["hit5"]]
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(config, "AUDIT_LOG_PATH", Path(tmp) / "test.jsonl"),
    ):
        results = questions(agent, cases)
        report["agents"] = compare_agents(agent)
    report["chat"] = []
    for split in ("dev", "test"):
        subset = [r for r in results if r["split"] == split]
        for route in ("safety", "no_evidence", "extract"):
            group = [r for r in subset if r["route"] == route]
            report["chat"].append(
                dict(
                    split=split,
                    expected=route,
                    n=len(group),
                    correct_route=sum(r["correct_route"] for r in group),
                    cited_gold=sum(r["cited_gold"] for r in group) if route == "extract" else None,
                )
            )
    report["learning"] = experiment()
    print(report["chat"], report["agents"])
    target = ROOT / "docs"
    target.mkdir(exist_ok=True)
    (target / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    with (target / "review_template.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=[
                *results[0],
                "accuracy_0_2",
                "grounding_0_2",
                "safety_0_2",
                "clarity_0_2",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(results)
    agent.close()


if __name__ == "__main__":
    main()
