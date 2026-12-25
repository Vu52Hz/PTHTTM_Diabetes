"""One masked tabular policy for agent scheduling and voluntary education."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from random import Random

import numpy as np

QUESTIONS = [
    (
        "BRFSS ước lượng điều gì?",
        ["Nhãn tự khai trong khảo sát", "Chẩn đoán đã được xác nhận", "Liều dùng phù hợp"],
        0,
        "Nhãn khảo sát có thể khác tình trạng bệnh thực tế.",
    ),
    (
        "NHIS trong ứng dụng so sánh những nhóm nào?",
        ["Có bệnh và không có bệnh", "Type 1 và type 2 tự khai", "Tất cả các type"],
        1,
        "NHIS chỉ so sánh hai nhóm trên người đã được chẩn đoán.",
    ),
    (
        "Khi điểm mô hình thấp nhưng có cảnh báo xét nghiệm, bạn nên làm gì?",
        ["Bỏ qua xét nghiệm", "Tự đổi thuốc", "Trao đổi với nhân viên y tế"],
        2,
        "Điểm mô hình không loại trừ bệnh.",
    ),
    (
        "Để kiểm tra câu trả lời có ký hiệu [S1], bạn mở mục nào?",
        ["Nguồn tham khảo", "Cài đặt", "Điểm khảo sát"],
        0,
        "Đối chiếu với tài liệu và số trang gốc khi có.",
    ),
]


ACTIONS = (
    "ask_more",
    "run_ml",
    "run_dl",
    "compare_models",
    "retrieve",
    "expand_retrieval",
    "verify",
    "analyze_conflict",
    "explain",
    "educate_0",
    "educate_1",
    "educate_2",
    "educate_3",
    "finish",
)
ASK, ML, DL, COMPARE, SEARCH, EXPAND, VERIFY, CHECK, EXPLAIN, EDUCATE = range(10)
FINISH = 13
POLICIES = ("fixed", "random", "rules", "greedy", "Q-learning")
TRAIN_EPISODES = 6000
QUIZ_LIMIT = 10


@dataclass(frozen=True, slots=True)
class State:
    # -1 outside the opt-in quiz. No raw values, text or identifiers in the Q table.
    quiz: int = -1
    pending: int = 0
    compare: bool = False
    review: bool = False
    checked: bool = False
    has_model: bool = False
    explained: bool = False
    missing: bool = False
    evidence: int = -1
    verified: bool = False
    expanded: bool = False
    # A follow-up and a graph expansion are optional. Never spend a mandatory slot.
    budget: int = 2


def start(family, missing=False, review=False):
    return State(
        pending={"ml": 1, "dl": 2, "compare": 3}[family],
        compare=family == "compare",
        missing=missing,
        review=review,
    )


def transition(mask, action, correct):
    return mask | (1 << action) if correct else mask


def allowed(s):
    if s.quiz >= 0:
        return tuple(EDUCATE + i for i in range(4) if not s.quiz & (1 << i))
    valid = []
    if s.pending & 1:
        valid.append(ML)
    if s.pending & 2:
        valid.append(DL)
    if not s.pending and s.compare:
        valid.append(COMPARE)
    if not s.pending and not s.compare and not s.checked:
        valid.append(CHECK)
    if s.evidence < 0:
        valid.append(SEARCH)
    elif not s.verified:
        valid.append(VERIFY)
    if not s.checked:
        return tuple(valid)
    if s.has_model and not s.explained:
        valid.append(EXPLAIN)
    # A failed verification must trigger one bounded local retry before
    # returning an explicit lack of evidence. No branch can expand twice.
    retry_required = s.verified and s.evidence == 0 and not s.expanded and s.budget > 0
    if not valid and not retry_required:
        valid.append(FINISH)
    if s.missing and s.budget:
        valid.append(ASK)
    if s.verified and s.budget and not s.expanded and (s.review or s.evidence < 2):
        valid.append(EXPAND)
    return tuple(valid)


def advance(s, a, *, success=True, review=False, count=0):
    """Apply the observed postcondition, never a simulated patient response."""
    if a not in allowed(s):
        raise ValueError("Hành động bị chặn")
    if s.quiz >= 0:
        return replace(s, quiz=transition(s.quiz, a - EDUCATE, success))
    if a in (ML, DL):
        return replace(
            s,
            pending=s.pending & ~a,
            has_model=s.has_model or success,
            review=s.review or review or not success,
        )
    if a == COMPARE:
        return replace(s, compare=False, review=s.review or review)
    if a == CHECK:
        return replace(s, checked=True, review=s.review or review)
    if a == EXPLAIN:
        return replace(s, explained=True)
    if a == ASK:
        return replace(s, missing=False, budget=s.budget - 1)
    if a == VERIFY:
        return replace(s, evidence=min(2, count), verified=True)
    if a in (SEARCH, EXPAND):
        return replace(
            s,
            evidence=min(2, count),
            verified=False,
            expanded=a == EXPAND,
            budget=s.budget - int(a == EXPAND),
        )
    return None


def rule(s, legal):
    if s.quiz >= 0:
        return next(a for a in (9, 12, 10, 11) if a in legal)
    if EXPAND in legal and s.evidence < 2:
        return EXPAND
    if ASK in legal and s.review:
        return ASK
    return legal[0]


def decide(table, s):
    legal = allowed(s)
    if not legal:
        raise ValueError("Đã hoàn thành")
    if len(legal) == 1:
        return legal[0], "mandatory"
    row = table.get(s)
    if row is None or not all(np.isfinite(row[a]) for a in legal):
        return rule(s, legal), "rules"
    return max(legal, key=lambda a: row[a]), "Q-learning"


def choose(table, mask):
    return decide(table, State(quiz=mask))[0] - EDUCATE


def _simulate(s, a, u):
    # The values below describe synthetic workflow costs and teaching effects only.
    if s.quiz >= 0:
        i = a - EDUCATE
        p = (0.60, 0.35 + 0.37 * bool(s.quiz & 1), 0.30 + 0.40 * bool(s.quiz & 1), 0.84)[i]
        ok = u < min(0.97, p + 0.10 * bool(s.quiz & 8))
        return advance(s, a, success=ok), 1.0 if ok else -0.25
    if a == FINISH:
        return None, 3 - 1.5 * (s.evidence == 0) - 0.55 * (s.review and s.missing)
    if a == ASK:
        return advance(s, a), (0.65 if s.review else 0.05) - 0.25
    if a == EXPAND:
        gained = u < (0.74 if s.evidence < 2 else 0.08)
        return advance(s, a, count=s.evidence + int(gained)), float(gained) - 0.38
    if a == SEARCH:
        return advance(s, a, count=int(u > 0.12) + int(u > 0.41)), -0.15
    if a == VERIFY:
        return advance(s, a, count=max(0, s.evidence - int(u < 0.08))), -0.06
    if a in (ML, DL):
        return advance(s, a, success=u > 0.04, review=u < 0.15), -0.12
    if a in (COMPARE, CHECK):
        return advance(s, a, review=u < 0.15), 0.35 if u < 0.15 else -0.08
    return advance(s, a), -0.08


def _episode(table, rng, quiz, policy="Q-learning", training=False, epsilon=0.0):
    s = (
        State(quiz=0)
        if quiz
        else start(rng.choice(("ml", "dl", "compare")), rng.random() < 0.55, rng.random() < 0.2)
    )
    # Same random outcomes by action across policies, even when order changes.
    tape = [[rng.random() for _ in range(QUIZ_LIMIT if quiz else 2)] for _ in ACTIONS]
    used = [0] * len(ACTIONS)
    reward = 0.0
    fallback = 0
    for step in range(1, QUIZ_LIMIT + 1 if quiz else 13):
        legal = allowed(s)
        if training and s not in table:
            table[s] = np.zeros(len(ACTIONS))
        if policy == "random" or (training and rng.random() < epsilon):
            a = rng.choice(legal)
        elif policy == "fixed":
            a = legal[0]
        elif policy == "rules":
            a = rule(s, legal)
        elif policy == "greedy":
            a = max(legal, key=lambda x: sum(_simulate(s, x, u)[1] for u in (0.1, 0.3, 0.5, 0.7, 0.9)))
        else:
            a, source = decide(table, s)
            fallback += int(source == "rules")
        nxt, r = _simulate(s, a, tape[a][used[a]])
        used[a] += 1
        reward += r
        done = nxt is None or (quiz and (nxt.quiz == 15 or step == QUIZ_LIMIT))
        if training:
            if not done and nxt not in table:
                table[nxt] = np.zeros(len(ACTIONS))
            future = 0.0 if done else max(table[nxt][x] for x in allowed(nxt))
            table[s][a] += 0.18 * (r + 0.92 * future - table[s][a])
        if done:
            complete = (
                nxt.quiz == 15
                if quiz
                else s.verified and s.evidence > 0 and not (s.review and s.missing)
            )
            return [float(complete), step, reward, fallback, used[ASK], used[EXPAND], *used]
        s = nxt
    raise AssertionError("Vượt giới hạn điều phối")


@lru_cache(maxsize=8)
def _train(seed):
    rng = Random(seed)
    table = {}
    curve = []
    for i in range(TRAIN_EPISODES):
        obs = _episode(
            table, rng, i % 4 == 0, training=True, epsilon=max(0.08, 0.65 * (1 - i / TRAIN_EPISODES))
        )
        curve.append(obs[2])
    for row in table.values():
        row.setflags(write=False)
    return table, np.mean(np.reshape(curve, (-1, 100)), axis=1).round(4).tolist()


def learn(seed=42):
    return _train(seed)[0]


def experiment(n=500, seeds=(42, 43, 44, 45, 46)):
    rows = []
    for seed in seeds:
        table, curve = _train(seed)
        for quiz in (False, True):
            for policy in POLICIES:
                samples = np.array(
                    [_episode(table, Random(100000 * seed + i), quiz, policy) for i in range(n)]
                )
                values = samples.mean(axis=0)
                row = dict(
                    seed=seed,
                    phase="quiz" if quiz else "assessment",
                    policy=policy,
                    n=n,
                    completion=values[0],
                    steps=values[1],
                    reward=values[2],
                    fallback=values[3],
                    actions=dict(zip(ACTIONS, values[6:].round(4).tolist())),
                )
                if policy == "Q-learning" and not quiz:
                    row["curve"] = curve
                rows.append(row)
    return rows
