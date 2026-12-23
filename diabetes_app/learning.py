"""Toy educational policy only. The assessment path never imports or uses this table."""

from functools import lru_cache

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


def transition(mask, action, correct):
    return mask | (1 << action) if correct else mask


def available(mask):
    return [i for i in range(len(QUESTIONS)) if not mask & (1 << i)]


def choose(table, mask):
    return max(available(mask), key=lambda i: table[mask, i])


def simulate(rng, table, train=False, baseline=False):
    mask = 0
    for t in range(10):
        actions = available(mask)
        a = (
            int(rng.choice(actions))
            if train and rng.random() < 0.2
            else (actions[0] if baseline else choose(table, mask))
        )
        # Hypothetical learning effects, not observed medical or learner data.
        p = [0.60, 0.35 + 0.37 * bool(mask & 1), 0.30 + 0.40 * bool(mask & 1), 0.84][a]
        p = min(0.97, p + 0.1 * bool(mask & 8))
        new = transition(mask, a, rng.random() < p)
        next_actions = available(new)
        if train:
            reward = 1.0 if new != mask else -0.25
            future = max((table[new, i] for i in next_actions), default=0)
            table[mask, a] += 0.08 * (reward + 0.9 * future - table[mask, a])
        mask = new
        if not next_actions:
            break
    return mask.bit_count(), t + 1


@lru_cache(maxsize=8)
def learn(seed=42):
    table = np.zeros((2 ** len(QUESTIONS), len(QUESTIONS)))
    rng = np.random.default_rng(seed)
    for _ in range(1200):
        simulate(rng, table, train=True)
    return table


def experiment():
    rows = []
    for seed in range(5):
        table = learn(seed)
        for policy in ("fixed", "Q-learning"):
            rng = np.random.default_rng(100 + seed)
            trials = np.array([simulate(rng, table, baseline=policy == "fixed") for _ in range(500)])
            rows.append(
                dict(
                    seed=seed,
                    policy=policy,
                    completion=float(np.mean(trials[:, 0] == len(QUESTIONS))),
                    steps=float(trials[:, 1].mean()),
                    correct=float(trials[:, 0].mean()),
                )
            )
    return rows
