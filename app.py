"""Vietnamese Streamlit app. All remote operations are opt-in per session."""

import pandas as pd
import streamlit as st

from diabetes_app.interface import STEPS, banner, header, notice, reveal_step, score_chart, section
from diabetes_app.knowledge.graph import format_edge
from diabetes_app.report import report_bytes
from diabetes_app.research import comparisons, experiment_results, research, trace_view
from diabetes_app.survey import go_to, wizard

st.set_page_config(page_title="GlucoCare · Sức khỏe chủ động", page_icon="💙", layout="wide")
state = st.session_state


def evidence_view(docs):
    for i, doc in enumerate(docs, 1):
        with st.container(border=True):
            st.markdown(f"**[S{i}] {doc['title']}**")
            st.write(doc["text"])
            page = doc.get("page_start")
            origin = doc.get("source_name", "")
            if page:
                origin += f" · trang {page}"
            st.caption(origin + " · " + ", ".join(doc.get("retrieval_methods", [])))
            for edge in doc.get("graph_edges", [])[:4]:
                st.caption(f"Bước {edge['hop']} · " + format_edge(edge))
            if doc.get("source_url"):
                st.link_button("Mở nguồn gốc", doc["source_url"])
            if doc.get("translation_status") in {"vietnamese_summary", "summary"}:
                st.caption("Bản tóm lược tiếng Việt. Vui lòng đối chiếu bản gốc khi cần.")
            elif doc.get("translation_status") == "machine_translated":
                st.caption("Bản dịch tự động.")
            if doc.get("original_text") and doc["original_text"] != doc["text"]:
                st.text(doc["original_text"])


def results(assessment):
    section("chart", "Kết quả đánh giá")
    notice()
    if assessment.get("errors"):
        for error in assessment["errors"]:
            st.error(error)
        return
    for conflict in assessment["conflicts"]:
        st.warning(conflict)
    for prompt in assessment.get("follow_up", []):
        st.info(prompt)
    comparisons(assessment)
    if pred := assessment["prediction"]:
        a, b = st.columns(2)
        with a:
            st.caption("Nhãn khảo sát BRFSS")
            st.write("Cần xem lại" if pred.get("needs_review") else pred["predicted_label"])
            st.metric("Điểm gộp hai lớp 1 và 2", f"{pred['screening_score']:.1%}")
            st.caption(
                f"{pred['model_name']} · {len(pred['feature_columns'])} biến. Hệ số chọn nhãn có thể làm kết quả khác cột điểm cao nhất."
            )
        with b:
            score_chart(pred["class_probabilities"])
        if exp := assessment.get("explanation"):
            with st.expander("Vì sao điểm gộp thay đổi?"):
                st.write(
                    f"Điểm hồ sơ tham chiếu là {exp['baseline']:.1%}. Biểu đồ thể hiện đóng góp Shapley ước lượng theo điểm phần trăm. Đây là liên hệ trong mô hình, không xác lập nguyên nhân bệnh."
                )
                effects = pd.Series(exp["effects"], name="Điểm phần trăm").mul(100)
                st.bar_chart(effects.head(8), horizontal=True, color="#0B8C9C")
                st.dataframe(
                    pd.DataFrame({"Tham chiếu": exp["reference"], "Đóng góp (điểm %)": effects}).round(2)
                )
        else:
            st.caption("Chưa tính được đóng góp từng biến.")
    if nhis := assessment.get("type_prediction"):
        section("report", "NHIS · Thử nghiệm hồi cứu")
        st.write("Cần xem lại" if nhis.get("needs_review") else nhis["predicted_label"])
        st.caption(
            "Ước lượng nhãn tự khai trong hai nhóm đã mắc bệnh. Không dùng để xác định type, loại trừ type khác hoặc chọn điều trị."
        )
    if nhanes := assessment.get("nhanes_prediction"):
        section("lab", "NHANES · Ước tính nhóm HbA1c", "Nghiên cứu")
        a, b = st.columns(2)
        a.metric("Điểm cho nhóm HbA1c ≥ 5,7%", f"{nhanes['class_probabilities'][1]:.1%}")
        b.caption(f"Nhãn dự đoán · {nhanes['model_name']}")
        b.write("Cần xem lại" if nhanes["needs_review"] else nhanes["predicted_label"])
        st.caption(
            "Điểm mô hình khác với chỉ số HbA1c đo được. Hệ số chọn lớp có thể làm nhãn khác nhóm có điểm cao nhất. "
            "Kết quả chưa được kiểm chứng tại Việt Nam và không thay thế xét nghiệm."
        )
    experiment_results(assessment)
    st.divider()
    a, b = st.columns(2, gap="medium")
    with a:
        section("lab", "Xét nghiệm")
        for flag in assessment["rule_flags"]:
            st.write(flag)
        st.markdown(
            "[Đối chiếu hướng dẫn xét nghiệm của NIDDK](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis)"
        )
    with b:
        section("health", "Dấu hiệu theo luật")
        analysis = assessment["type_analysis"]
        for item in analysis["candidates"] + analysis["signals"]:
            st.write(item)
        st.caption(analysis["limitations"])
    st.markdown("**Nội dung nên trao đổi với nhân viên y tế**")
    for item in assessment["advice"]:
        st.write("•", item)
    with st.expander("Tài liệu liên quan"):
        evidence_view(assessment["evidence"])
    trace_view(assessment)
    with st.expander("Lịch sử đánh giá trong phiên"):
        st.caption("Tối đa 10 lần gần nhất. Điểm giữa các mô hình không thể hiện diễn tiến bệnh.")
        frame = pd.DataFrame(state.assessments).set_index("Lần")
        if len(frame) > 1:
            st.line_chart(frame["Điểm gộp (%)"])
        st.dataframe(frame)
    try:
        st.download_button(
            "Tải tóm tắt PDF",
            report_bytes(assessment),
            "GlucoCare.pdf",
            "application/pdf",
            icon=":material/download:",
            on_click="ignore",
        )
    except (RuntimeError, OSError, ValueError):
        st.caption("Chưa xuất được PDF. Kiểm tra phông tiếng Việt trên máy chủ.")


def chat(coordinator):
    section("chat", "Hỏi đáp có nguồn")
    history = state.setdefault("chat_history", [])
    if state.groq or state.embed or state.use_db:
        st.info("Đang bật dịch vụ ngoài. Kiểm tra mục Cài đặt và tránh nhập thông tin định danh.")
    else:
        st.caption("Tra cứu trong kho tài liệu trên máy. Vui lòng không nhập thông tin định danh.")
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        explain = st.button(
            "Giải thích kết quả gần nhất trên máy",
            key="explain",
            icon=":material/analytics:",
            wrap=True,
            disabled=not state.get("latest_assessment"),
        )
        st.button(
            "Xóa hội thoại",
            key="clear_chat",
            icon=":material/delete_outline:",
            on_click=history.clear,
            disabled=not history,
        )
    suggestion = None
    if not history:
        st.markdown("**Câu hỏi gợi ý**")
        with st.container(key="suggestions"):
            columns = st.columns(2)
            for i, question in enumerate(coordinator.SUGGESTED_QUESTIONS):
                if columns[i % 2].button(
                    question,
                    key=f"question_{i}",
                    width="stretch",
                    wrap=True,
                    icon=":material/arrow_outward:",
                    icon_position="right",
                ):
                    suggestion = question
    else:
        with st.container(height=420, autoscroll=True, border=False):
            for message in history:
                user = message["role"] == "user"
                avatar = ":material/person:" if user else ":material/health_and_safety:"
                with st.chat_message(message["role"], avatar=avatar):
                    if user:
                        st.text(message["content"])
                    else:
                        st.markdown(message["content"])
                        if message.get("trace"):
                            trace_view(message)
                        if message.get("evidence"):
                            st.caption(
                                {
                                    "personal": "Giải thích tại máy",
                                    "verified": "Groq chọn câu đã đối chiếu nguồn",
                                }.get(message.get("route"), "Trích từ kho kiến thức")
                            )
                            with st.expander("Nguồn tham khảo"):
                                evidence_view(message["evidence"])
    question = st.chat_input("Nhập câu hỏi về đái tháo đường…", max_chars=1200)
    query = (suggestion or question or "").strip()
    if explain or query:
        with st.spinner("Đang đối chiếu tài liệu…"):
            if explain:
                response = coordinator.answer_question(
                    "Giải thích", assessment=state.latest_assessment, personal=True
                )
                request = {"role": "user", "content": "Giải thích kết quả gần nhất", "private": True}
            else:
                response = coordinator.answer_question(
                    query,
                    assessment=state.get("latest_assessment"),
                    history=history,
                    allow_external_llm=state.groq,
                    allow_embedding=state.embed,
                )
                request = {"role": "user", "content": query}
        history.extend([request, {"role": "assistant", "content": response["answer"], **response}])
        st.rerun()
    notice()


def guide():
    section("book", "Cách đọc kết quả")
    notice()
    for title, body in [
        (
            "Điểm khảo sát BRFSS có ý nghĩa gì?",
            "BRFSS ước lượng ba nhãn khảo sát. Điểm gộp bằng tổng điểm tiền đái tháo đường và đái tháo đường. "
            "Hệ số chọn nhãn không làm thay đổi điểm này. Dữ liệu đến từ khảo sát tại Hoa Kỳ, "
            "chưa kiểm định trên quần thể Việt Nam.",
        ),
        (
            "Ứng dụng diễn giải xét nghiệm thế nào?",
            "Xét nghiệm được xử lý bằng luật riêng. Điểm khảo sát thấp không phủ nhận cảnh báo xét nghiệm. "
            "Để trống các chỉ số chưa có và xác nhận tình trạng thai kỳ ở bước 3.",
        ),
        (
            "Khi nào có thể thử phân loại type bằng NHIS?",
            "Ở bước 3, mở mục Tiền sử và thử nghiệm phân loại type NHIS. Mô hình chỉ so sánh hai nhãn "
            "type 1 và 2 tự khai ở người lớn đã được chẩn đoán, chưa rõ type và ngoài bối cảnh thai kỳ. "
            "Tuổi chẩn đoán và BMI hiện tại không thể xác nhận type.",
        ),
        (
            "Khi nào có thể thử NHANES?",
            "Ở bước Xét nghiệm, nhập tuổi theo năm, xác nhận chưa được chẩn đoán và hiện không mang thai. "
            "Mở NHANES để nhập vòng eo (cm), HDL và cholesterol toàn phần (mg/dL). "
            "Mô hình dành cho người từ 20 tuổi và ước tính một lần đo HbA1c theo mốc 5,7%. "
            "Nếu đã nhập HbA1c, ứng dụng ưu tiên kết quả đo. Mô hình bỏ sót nhiều trường hợp ở nhóm 20–39 tuổi.",
        ),
        (
            "Câu trả lời lấy từ đâu?",
            "Ứng dụng tra cứu theo từ khóa, vector và quan hệ trong đồ thị tại máy. Mở Nguồn tham khảo để xem tên tài liệu, "
            "số trang nếu có và bản gốc. Bạn có thể bật riêng Neo4j, Gemini và Groq trong Cài đặt.",
        ),
        (
            "Làm cách nào để xóa dữ liệu?",
            "Chọn Cài đặt → Xóa dữ liệu phiên để xóa thông tin đã nhập, kết quả và hội thoại trong phiên. "
            "Nhật ký lưu trạng thái kỹ thuật và thời gian xử lý. Tệp PDF đã tải về vẫn nằm trên máy bạn.",
        ),
    ]:
        with st.expander(title, expanded=title.startswith("Điểm")):
            st.write(body)


page, coordinator = header()
if page == "assess" and state.get("step") == len(STEPS):
    page = "result"
banner(page)
with st.container(key="panel"):
    if page == "assess":
        wizard(coordinator)
    elif page == "result":
        results(state.latest_assessment)
        st.button("Chỉnh sửa thông tin", key="edit", icon=":material/edit:", on_click=go_to, args=(0,))
    elif page == "chat":
        chat(coordinator)
    elif page == "research":
        research(coordinator)
    else:
        guide()

reveal_step()
