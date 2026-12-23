"""Small offline Vietnamese retrieval regression set, not a clinical validation."""

import json
from time import perf_counter
from unittest.mock import patch

from diabetes_app.agents import CoordinatorAgent
from diabetes_app.config import PROJECT_ROOT


def evaluate():
    qa = json.loads((PROJECT_ROOT / "tests/rag_cases.json").read_text(encoding="utf8"))
    agent = CoordinatorAgent()
    ranks, rejections, latencies, misses = [], [], [], []
    with patch.object(agent.monitor, "record"):
        for question, accepted in qa:
            start = perf_counter()
            result = agent.answer_question(question)
            latencies.append(perf_counter() - start)
            ids = [d["id"].split("::")[0] for d in result["evidence"][:5]]
            if not accepted:
                rejections.append(not ids)
            else:
                ranks.append(next((i for i, k in enumerate(ids, 1) if k in accepted), 0))
            if (not accepted and ids) or (accepted and not ranks[-1]):
                misses.append({"question": question, "results": ids})
    agent.close()
    return {
        "questions": len(qa),
        "in_scope": len(ranks),
        "out_of_scope": len(rejections),
        "hit@1": ranks.count(1) / len(ranks),
        "hit@5": sum(bool(r) for r in ranks) / len(ranks),
        "mrr@5": sum(1 / r for r in ranks if r) / len(ranks),
        "rejection_rate": sum(rejections) / len(rejections),
        "mean_ms": 1000 * sum(latencies) / len(qa),
        "misses": misses,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
