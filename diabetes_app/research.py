"""Local learning tools, model cards, audit aggregates and document review."""

import hmac
import json
import os
from collections import deque

import pandas as pd
import streamlit as st

from . import config
from .interface import section
from .knowledge import review
from .knowledge.graph import NODES, RELATIONS, edges, format_edge, neighborhood
from .learning import QUESTIONS, choose, learn, transition


def trace_view(result):
    with st.expander(f"Nhật ký xử lý · {result['elapsed_ms']:.0f} ms"):
        st.caption("Mã yêu cầu " + result["request_id"])
        frame = pd.DataFrame(result["trace"])
        st.dataframe(
            frame[["agent", "task", "status", "execution_time_ms", "model_version", "error"]],
            hide_index=True,
        )
        st.bar_chart(frame.set_index("agent")["execution_time_ms"], horizontal=True, color="#1371c5")


def comparisons(result):
    for msg in result["model_warnings"]:
        st.info(msg)
    for name, variants in result["comparison"].items():
        if len(variants) < 2:
            continue
        rows = []
        for k, v in variants.items():
            if v:
                rows.append(
                    {
                        "Họ": k.upper(),
                        "Mô hình": v["model_name"],
                        "Nhãn": "Cần xem lại" if v["needs_review"] else v["predicted_label"],
                        **{f"Nhóm {i}": f"{p:.1%}" for i, p in v["class_probabilities"].items()},
                    }
                )
        if rows:
            st.markdown("**So sánh " + name.upper() + "**")
            st.dataframe(rows, hide_index=True)


def graph_view(kb):
    section("book", "Đồ thị tri thức", f"{len(NODES)} thực thể · {len(edges())} quan hệ")
    a, b = st.columns([2, 1])
    root = a.selectbox(
        "Chọn thực thể",
        list(NODES),
        index=list(NODES).index("type1"),
        format_func=lambda k: NODES[k]["name"],
    )
    depth = b.selectbox("Số bước liên kết", [1, 2])
    links = list(neighborhood([root], depth))
    # DOT strings come exclusively from the fixed vocabulary.
    ids = sorted({root} | {e[key] for e in links for key in ("subject", "object")})
    dot = [
        'digraph gc { rankdir=LR; graph [bgcolor="transparent",ranksep=.6]; node [shape=box style="filled,rounded" color="#c7e5f5" fontcolor="#123e67" fontsize=14]; edge [color="#78afcd" fontcolor="#116398" fontsize=11];'
    ]
    for k in ids:
        color = "#9ce6d7" if k == root else "#eaf6ff"
        dot.append(f'"{k}" [label="{NODES[k]["name"]}" fillcolor="{color}"];')
    for e in links:
        dot.append(f'"{e["subject"]}" -> "{e["object"]}" [label="{RELATIONS[e["relation"]]}"];')
    st.graphviz_chart("\n".join(dot + ["}"]), width="stretch")
    if links:
        i = st.selectbox(
            "Đối chiếu nguồn cho từng liên kết",
            range(len(links)),
            format_func=lambda i: format_edge(links[i]),
        )
        d = next((d for d in kb.documents if d["id"] == links[i]["evidence"]), None)
        if d:
            st.markdown("**" + d["title"] + "**")
            st.write(d["text"])
            st.caption(
                f"{d['source_name']} · {d['id']}"
                + (f" · trang {d['page_start']}" if d.get("page_start") else "")
            )
            if d.get("source_url"):
                st.link_button("Đọc tài liệu", d["source_url"])


def performance():
    section("chart", "Kết quả trên năm kiểm tra")
    task = st.radio("Bài toán", ["BRFSS", "NHIS"], horizontal=True)
    stem = "diabetes" if task == "BRFSS" else "type"
    path = (config.MODEL_PATH if stem == "diabetes" else config.TYPE_MODEL_PATH).with_name(
        stem + "_evaluation.json"
    )
    if not path.exists():
        st.info("Cài gói từ Colab để xem báo cáo.")
        return
    report = review.read(path)
    st.caption(
        f"Năm {report['test_year']} · {report['rows']:,} mẫu · ML được chọn trên validation · {report['winner']}"
    )
    rows = {"ML mặc định": report["test_argmax"], "ML hiệu chỉnh": report["test_validation_tuned"]}
    for family, entry in report.get("families", {}).items():
        if family.lower() != "ml":
            rows[family.upper()] = entry["scores"]
    frame = pd.DataFrame(rows).T
    selected = frame[["macro_f1", "balanced_acc", "recall_1", "precision_1"]]
    st.bar_chart(selected.T, stack=False)
    st.dataframe(frame.round(4))
    st.caption(
        "Nhóm 1 tương ứng với "
        + ("tiền đái tháo đường tự khai." if task == "BRFSS" else "type 1 tự khai.")
        + " Mẫu từ Hoa Kỳ, chưa thẩm định trên người Việt."
    )
    if not report.get("families"):
        st.info(
            "Gói đang cài chỉ có ML. Hãy chạy notebook mới để so sánh với DL trên cùng năm kiểm tra."
        )
    with st.expander("Đối chiếu theo nhóm và lựa chọn trên validation"):
        for key in ["subgroups", "cv", "validation"]:
            file = path.with_name(f"{stem}_{key}.csv")
            if file.exists():
                st.caption(file.name)
                st.dataframe(pd.read_csv(file, nrows=200), hide_index=True)


def benchmark(report):
    section("chart", "Truy xuất và điều phối")
    if not report:
        st.info("Chạy python -m scripts.evaluate_system để tạo báo cáo.")
        return
    split = st.radio("Bộ câu hỏi", ["test", "dev"], horizontal=True)
    st.caption(
        f"Kết quả lưu từ lần đo ngoại tuyến · {report['kb']} tài liệu · {report['index']}. Bộ câu hỏi nội bộ, chưa thẩm định độc lập."
    )
    df = pd.DataFrame([m for m in report["ranking"] if m["split"] == split]).set_index("mode")
    st.bar_chart(df[["hit1", "hit3", "hit5"]], stack=False)
    st.dataframe(df.drop(columns="split"))
    st.caption(
        "Hit@k cho biết tỉ lệ truy vấn tìm được ít nhất một tài liệu đích. Recall@5 đo phần tài liệu đích được tìm thấy. MRR@5 ưu tiên tài liệu đúng xuất hiện sớm."
    )
    st.markdown("**Kiểm tra câu trả lời và định tuyến**")
    st.dataframe([m for m in report["chat"] if m["split"] == split], hide_index=True)
    st.caption(
        "cited_gold đếm câu có tài liệu đích trong hai trích dẫn. Chỉ số này chưa đánh giá tính đầy đủ của nội dung."
    )
    st.markdown("**Thử bỏ từng thành phần**")
    st.dataframe(report["agents"], hide_index=True)
    st.caption(
        "Năm tình huống giả lập lặp 10 lần mỗi cấu hình. Các cột by_test lần lượt kiểm tra đầu vào sai, mâu thuẫn, nguồn, lỗi mô hình và thai kỳ. Điểm này chỉ đo hành vi phần mềm."
    )


def monitoring():
    section("pulse", "Hoạt động của các tác tử")
    if not config.AUDIT_LOG_PATH.exists():
        st.info("Chưa có lượt xử lý.")
        return
    events = []
    with config.AUDIT_LOG_PATH.open(encoding="utf-8") as handle:
        for line in deque(handle, maxlen=300):
            try:
                item = json.loads(line)
                if item.get("workflow_version") == "gc-v3":
                    events.extend(
                        {k: e[k] for k in ("agent", "status", "execution_time_ms")}
                        for e in item["events"]
                    )
            except (ValueError, KeyError, TypeError):
                continue
    if not events:
        st.caption("Cần ít nhất một yêu cầu từ phiên bản mới.")
        return
    frame = pd.DataFrame(events)
    status = pd.crosstab(frame.agent, frame.status)
    timing = frame.groupby("agent").execution_time_ms
    st.caption("Tổng hợp tối đa 300 yêu cầu gần nhất trên máy. Thời gian tính bằng mili giây.")
    st.bar_chart(
        pd.DataFrame({"P50": timing.median(), "P95": timing.quantile(0.95)}),
        horizontal=True,
        stack=False,
    )
    st.dataframe(status)


def quiz(report):
    section("book", "Thực hành đọc kết quả")
    st.caption(
        "Mô phỏng Q-learning chọn thứ tự câu hỏi dựa trên các câu bạn đã trả lời đúng. Bài tập độc lập với hồ sơ sức khỏe."
    )
    state = st.session_state
    mask = state.get("quiz_mask", 0)
    if state.get("feedback"):
        st.info(state.feedback)
    st.progress(
        mask.bit_count() / len(QUESTIONS), text=f"Đã hoàn thành {mask.bit_count()}/{len(QUESTIONS)}"
    )
    if mask.bit_count() < len(QUESTIONS):
        action = choose(learn(), mask)
        title, opts, correct, note = QUESTIONS[action]
        choice = st.radio(title, opts, index=None, key=f"quiz_{action}")
        if st.button("Kiểm tra", disabled=choice is None):
            right = choice == opts[correct]
            state.quiz_mask = transition(mask, action, right)
            state.feedback = ("Chính xác. " if right else "Hãy thử lại. ") + note
            st.rerun()
    else:
        st.success("Bạn đã hoàn thành bài tập.")
        if st.button("Làm lại"):
            state.quiz_mask = 0
            state.feedback = ""
            st.rerun()
    if report:
        with st.expander("Thí nghiệm chọn câu hỏi"):
            st.caption(
                "5 hạt giống, mỗi hạt mô phỏng 500 lượt học cho từng chiến lược. Xác suất đúng được giả định, chưa có dữ liệu người học thật."
            )
            st.bar_chart(
                pd.DataFrame(report["learning"]).pivot(
                    index="seed", columns="policy", values="completion"
                ),
                stack=False,
            )
            st.dataframe(report["learning"], hide_index=True)


def editor():
    section("report", "Duyệt bản dịch PDF")
    secret = os.getenv("GLUCOCARE_ADMIN_TOKEN", "")
    if len(secret) < 16:
        st.info(
            "Chế độ biên tập đang khóa. Quản trị viên cần đặt GLUCOCARE_ADMIN_TOKEN trong .env trên máy cá nhân."
        )
        return
    token = st.text_input("Mã biên tập", type="password", key="editor_key")
    if not hmac.compare_digest(token.encode(), secret.encode()):
        return
    pages = review.read(config.PDF_PROCESSED_DOCUMENTS_PATH).get("documents", [])
    if not pages:
        st.info("Cần trích xuất tài liệu trước.")
        return
    path = config.PROJECT_ROOT / "data/reviewed_pages.json"
    overlay = review.read(path)

    def label(i):
        p = pages[i]
        return f"{p['source_name']} · trang {p['page_start']} · {p['translation_status']}"

    d = pages[st.selectbox("Tài liệu và trang", range(len(pages)), format_func=label)]
    saved = overlay.get(d["id"], {})
    key = review.signature(d)
    if saved and saved["source"] != key:
        st.warning("Bản duyệt đã cũ. Hãy kiểm tra lại.")
        saved = {}
    if saved:
        st.success("Đã lưu bản duyệt " + saved["date"][:10])
    if d.get("extraction_warning"):
        st.warning(d["extraction_warning"])
    if st.checkbox("Xem trang gốc"):
        import pymupdf

        try:
            with pymupdf.open(review.page_source(d)) as pdf:
                st.image(pdf[d["page_start"] - 1].get_pixmap(dpi=110).tobytes("png"))
        except Exception:
            st.warning("Không đọc được PDF gốc.")
    for table in d.get("tables", []):
        st.dataframe(table)
    values = []
    for i, seg in enumerate(d["translation_segments"]):
        st.caption(f"Đoạn {i + 1} · {seg['translation_status']}")
        st.text(seg["original_text"])
        for issue in seg.get("translation_warnings", []):
            st.warning(issue)
        default = saved["values"][i] if saved else seg["text_vi"]
        values.append(st.text_area("Tiếng Việt", default, key=f"segment_{key}_{i}", height=160))
    confirm = st.checkbox(
        "Tôi đã đọc trang gốc, đối chiếu từng đoạn, số liệu và đơn vị.", key="approve_" + key
    )
    submit = st.button("Duyệt cả trang", disabled=not confirm)
    remove = st.button("Thu hồi bản duyệt", disabled=not saved)
    if submit or remove:
        try:
            review.update(d, None if remove else values)
            st.session_state.db_mode = None
            st.rerun()
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    st.caption("Khi nội dung thay đổi, khởi động lại các phiên khác và đồng bộ lại Neo4j nếu đang dùng.")


def research(coordinator):
    options = ["Mô hình", "Đồ thị tri thức", "Đánh giá hệ thống", "Giám sát", "Bài tập", "Duyệt PDF"]
    page = st.selectbox("Nội dung nghiên cứu", options, key="research_page")
    report = review.read(config.PROJECT_ROOT / "docs/evaluation.json")
    actions = [
        performance,
        lambda: graph_view(coordinator.kb),
        lambda: benchmark(report),
        monitoring,
        lambda: quiz(report),
        editor,
    ]
    actions[options.index(page)]()
