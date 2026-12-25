"""Four-step assessment. Keep incomplete answers in this Streamlit session only."""

from html import escape

import streamlit as st

from .config import MODEL_FEATURES
from .interface import STEPS, notice, progress, section
from .prediction.model_service import load_metadata, nhanes_features
from .prediction.schema import models_present

AGE = ["18–24"] + [f"{i}–{i + 4}" for i in range(25, 80, 5)] + ["80+"]
EDUCATION = [
    "Mẫu giáo hoặc chưa đi học",
    "Lớp 1–8",
    "Lớp 9–11",
    "Lớp 12 hoặc tương đương",
    "Sau phổ thông 1–3 năm",
    "Sau phổ thông từ 4 năm",
]
INCOME = [
    "<10",
    "10 đến dưới 15",
    "15 đến dưới 20",
    "20 đến dưới 25",
    "25 đến dưới 35",
    "35 đến dưới 50",
    "50 đến dưới 75",
    "75 trở lên",
]
HEALTH = ["Xuất sắc", "Rất tốt", "Tốt", "Trung bình", "Kém"]
QUESTIONS = {
    "HighBP": "Từng được báo tăng huyết áp ngoài thai kỳ?",
    "HighChol": "Từng được báo cholesterol cao?",
    "CholCheck": "Đã kiểm tra cholesterol trong 5 năm?",
    "Smoker": "Đã hút ít nhất 100 điếu thuốc trong đời?",
    "Stroke": "Từng đột quỵ?",
    "HeartDiseaseorAttack": "Bệnh mạch vành hoặc từng nhồi máu cơ tim?",
    "DiffWalk": "Khó đi bộ hoặc leo cầu thang nghiêm trọng?",
    "PhysActivity": "Hoạt động thể chất ngoài công việc trong 30 ngày?",
    "Fruits": "Ăn trái cây ít nhất một lần mỗi ngày?",
    "Veggies": "Ăn rau ít nhất một lần mỗi ngày?",
    "HvyAlcoholConsump": "Uống nhiều rượu bia theo BRFSS?",
    "AnyHealthcare": "Có bảo hiểm hoặc dịch vụ chăm sóc y tế?",
    "NoDocbcCost": "Trong năm qua có lúc không đi khám vì chi phí?",
}
HISTORY = {
    "unintentional_weight_loss": "Sụt cân không chủ ý khi khởi phát?",
    "ketoacidosis": "Từng nhiễm toan ceton?",
    "very_high_glucose": "Đường huyết rất cao lúc khởi phát theo bác sĩ?",
    "family_diabetes_multiple_generations": "Gia đình có nhiều thế hệ mắc bệnh?",
    "pancreatic_disease_or_related_medicine": "Bệnh tụy hoặc thuốc liên quan theo bác sĩ?",
}
TESTS = {
    "a1c": ("HbA1c (%)", "a1c_percent", 30.0),
    "fasting": ("Đường huyết đói (mg/dL)", "fasting_glucose_mg_dl", 1000.0),
    "ogtt": ("OGTT sau 2 giờ (mg/dL)", "ogtt_2h_mg_dl", 1000.0),
    "random_glucose": ("Đường huyết bất kỳ (mg/dL)", "random_glucose_mg_dl", 1000.0),
}
NHANES_INPUTS = {
    "waist_cm": ("Vòng eo (cm)", 350.0),
    "hdl_mg_dl": ("HDL (mg/dL)", 500.0),
    "total_cholesterol_mg_dl": ("Cholesterol toàn phần (mg/dL)", 2000.0),
}
YES_NO = {"Chưa rõ": None, "Không": False, "Có": True}


def optional(label, key):
    choice = st.selectbox(label, list(YES_NO), key=key, persist_state="page")
    return YES_NO[choice]


def choice(label, options, key, start=1, index=0, placeholder=None):
    return st.selectbox(
        label,
        list(range(start, start + len(options))),
        key=key,
        index=index,
        format_func=lambda x: options[x - start],
        placeholder=placeholder,
        persist_state="page",
    )


def number(label, low, high, key, **kwargs):
    return st.number_input(
        label,
        min_value=low,
        max_value=high,
        value=None,
        key=key,
        persist_state="page",
        placeholder=kwargs.pop("placeholder", "Để trống nếu chưa có"),
        **kwargs,
    )


def use_bmi(value):
    st.session_state.BMI = value


def personal():
    section("user", "Thông tin cá nhân", "Xử lý trên máy")
    left, right = st.columns(2, gap="medium")
    with left:
        age = choice("Nhóm tuổi", AGE, "Age", index=None, placeholder="Chọn nhóm tuổi")
    with right:
        sex = st.segmented_control(
            "Giới tính",
            [0, 1],
            key="Sex",
            width="stretch",
            persist_state="page",
            format_func=lambda x: [":material/female: Nữ", ":material/male: Nam"][x],
        )
    left, right = st.columns(2, gap="medium")
    with left:
        bmi = number(
            "Chỉ số BMI (kg/m²)",
            10.0,
            100.0,
            "BMI",
            step=0.1,
            placeholder="Ví dụ 22.5",
            help="BMI = cân nặng (kg) / chiều cao (m)²",
        )
    with right:
        education = choice(
            "Trình độ học vấn", EDUCATION, "Education", index=None, placeholder="Chọn trình độ học vấn"
        )
    with st.expander("Tính BMI từ chiều cao và cân nặng"):
        a, b = st.columns(2)
        with a:
            kg = number("Cân nặng (kg)", 20.0, 350.0, "weight", step=0.1)
        with b:
            cm = number("Chiều cao (cm)", 80.0, 250.0, "height", step=0.5)
        if cm and kg:
            value = round(kg / (cm / 100) ** 2, 1)
            if 10 <= value <= 100:
                st.button(f"Dùng BMI {value:.1f} kg/m²", on_click=use_bmi, args=(value,), key="use_bmi")
            else:
                st.warning("Kiểm tra lại đơn vị và số đo.")
    return dict(Age=age, Sex=sex, BMI=bmi, Education=education)


def health():
    section("health", "Sức khỏe và lối sống")
    st.caption("Kiểm tra các câu trả lời có sẵn và điều chỉnh cho phù hợp với bạn.")
    try:
        needed = set(load_metadata()["feature_columns"])
    except (ValueError, OSError, KeyError):
        needed = set(MODEL_FEATURES)
    fields = {}
    a, b, c = st.columns(3)
    with a:
        fields["GenHlth"] = choice("Sức khỏe chung", HEALTH, "GenHlth", index=2)
    with b:
        fields["MentHlth"] = st.number_input(
            "Ngày tinh thần không tốt trong 30 ngày", 0, 30, key="MentHlth", persist_state="page"
        )
    with c:
        fields["PhysHlth"] = st.number_input(
            "Ngày thể chất không tốt trong 30 ngày", 0, 30, key="PhysHlth", persist_state="page"
        )
    # NHIS needs HighChol even when the current BRFSS bundle omits it.
    keys = [key for key in QUESTIONS if key in needed or key == "HighChol"]
    columns = st.columns(2, gap="medium")
    for i, key in enumerate(keys):
        with columns[i % 2]:
            fields[key] = choice(QUESTIONS[key], ["Không", "Có"], key, 0)
    if "Income" in needed:
        fields["Income"] = choice("Thu nhập hộ/năm (nghìn USD)", INCOME, "Income")
    return fields


def clinical_info():
    section("lab", "Xét nghiệm và tiền sử")
    st.caption("Có thể bỏ qua bước này. Chỉ điền kết quả đã có và kiểm tra kỹ đơn vị đo.")
    left, right = st.columns(2, gap="medium")
    with left:
        pregnant = optional("Hiện đang mang thai?", "pregnant")
    with right:
        symptoms = optional("Khát nhiều, tiểu nhiều hoặc sụt cân không chủ ý?", "symptoms")
    clinical = dict(pregnant=pregnant, classic_hyperglycemia_symptoms=symptoms)
    columns = st.columns(2, gap="medium")
    for i, (key, (label, field, high)) in enumerate(TESTS.items()):
        with columns[i % 2]:
            clinical[field] = number(label, 0.01, high, key)
    if pregnant is None and any(clinical[field] is not None for _, field, _ in TESTS.values()):
        st.info("Hãy xác nhận tình trạng thai kỳ để hệ thống có thể diễn giải ngưỡng xét nghiệm.")
    st.markdown("**Thông tin cho NHIS và NHANES**")
    left, right = st.columns(2)
    with left:
        age = number("Tuổi hiện tại (năm)", 18, 120, "age_years")
    with right:
        diagnosed = optional("Đã được chẩn đoán đái tháo đường?", "diagnosed")
    info = dict(pregnant=pregnant, age_years=age, already_diagnosed=diagnosed)
    with st.expander("Tiền sử và thử nghiệm phân loại type NHIS", icon=":material/clinical_notes:"):
        a, b = st.columns(2)
        with a:
            info["known_diabetes_type"] = st.selectbox(
                "Type được bác sĩ thông báo",
                ["Chưa rõ", "Type 1", "Type 2", "Tiểu đường thai kỳ", "Type đặc hiệu khác"],
                key="known_type",
                persist_state="page",
            )
            info["age_at_diagnosis"] = number("Tuổi lúc chẩn đoán", 0, 120, "age_diagnosis")
            info["autoantibodies"] = st.selectbox(
                "Tự kháng thể đảo tụy",
                ["Chưa xét nghiệm", "Âm tính", "Dương tính"],
                key="antibodies",
                persist_state="page",
            )
        with b:
            info["diagnosed_during_pregnancy"] = optional(
                "Được chẩn đoán trong thai kỳ?", "diagnosed_pregnant"
            )
            info["bmi_at_diagnosis"] = number("BMI lúc chẩn đoán", 10.0, 100.0, "bmi_diagnosis")
            info["c_peptide_status"] = st.selectbox(
                "C-peptide",
                ["Chưa xét nghiệm", "Thấp theo bác sĩ", "Khác/không rõ"],
                key="peptide",
                persist_state="page",
            )
        columns = st.columns(2)
        for i, (key, label) in enumerate(HISTORY.items()):
            with columns[i % 2]:
                info[key] = optional(label, key)
        st.divider()
        st.write(
            "NHIS chỉ dành cho người lớn đã được chẩn đoán, chưa rõ type và ngoài bối cảnh thai kỳ."
        )
        info["request_type_model"] = st.checkbox(
            "Chạy thêm mô hình NHIS", key="nhis", persist_state="page"
        )
    with st.expander("NHANES · Thử nghiệm phân nhóm HbA1c", icon=":material/science:"):
        st.write(
            "Dành cho người từ 20 tuổi, chưa được chẩn đoán đái tháo đường, "
            "hiện không mang thai và chưa nhập HbA1c. Chọn tuổi theo năm và xác nhận tiền sử ở trên."
        )
        available = models_present()["nhanes"]
        if not available:
            st.info("Cài nhanes_models.zip bằng scripts.install_model rồi khởi động lại ứng dụng.")
        opted_in = st.checkbox(
            "Chạy thêm mô hình NHANES", key="nhanes", persist_state="page", disabled=not available
        )
        info["request_nhanes_model"] = opted_in and available
        if info["request_nhanes_model"]:
            st.caption("Dùng kết quả lipid theo mg/dL. Không nhập số đo mmol/L vào các ô này.")
            for col, (key, (label, high)) in zip(st.columns(3), NHANES_INPUTS.items()):
                with col:
                    clinical[key] = number(label, 0.01, high, key)
            try:
                nhanes_features({**st.session_state.personal, **st.session_state.health}, clinical, info)
            except ValueError as exc:
                st.warning(f"{exc} Nếu tiếp tục, hệ thống sẽ bỏ qua NHANES.")
            else:
                st.caption("Chỉ dùng cho nghiên cứu. Mô hình bỏ sót nhiều trường hợp ở nhóm 20–39 tuổi.")
    return clinical, info


def review(features, clinical, info):
    section("report", "Kiểm tra thông tin")
    facts = {
        "Nhóm tuổi": AGE[features["Age"] - 1],
        "Giới tính": ["Nữ", "Nam"][features["Sex"]],
        "BMI": f"{features['BMI']:g} kg/m²",
        "Học vấn": EDUCATION[features["Education"] - 1],
    }
    st.html(
        '<dl class="gc-facts">'
        + "".join(f"<div><dt>{key}</dt><dd>{escape(value)}</dd></div>" for key, value in facts.items())
        + "</dl>"
    )
    with st.expander("Sức khỏe và lối sống", expanded=True):
        st.write(f"Sức khỏe chung · {HEALTH[features['GenHlth'] - 1]}")
        st.write(
            f"Trong 30 ngày qua · {features['MentHlth']} ngày tinh thần không tốt, "
            f"{features['PhysHlth']} ngày thể chất không tốt."
        )
        for key, label in QUESTIONS.items():
            if key in features:
                st.write(label, "**Có**" if features[key] else "**Không**")
        if "Income" in features:
            st.write("Thu nhập hộ/năm (nghìn USD) ·", INCOME[features["Income"] - 1])
    with st.expander("Xét nghiệm và tiền sử", expanded=True):
        answers = {v: k for k, v in YES_NO.items()}
        st.write("Đang mang thai ·", answers[clinical["pregnant"]])
        st.write(
            "Khát nhiều, tiểu nhiều hoặc sụt cân ·", answers[clinical["classic_hyperglycemia_symptoms"]]
        )
        tests = [
            f"{label} · {clinical[field]:g}"
            for label, field, _ in TESTS.values()
            if clinical[field] is not None
        ]
        st.write("  \n".join(tests) or "Chưa nhập kết quả xét nghiệm.")
        st.write("Thử nghiệm phân loại NHIS ·", answers[info["request_type_model"]])
        st.write("Thử nghiệm NHANES ·", answers[info.get("request_nhanes_model", False)])
        if info.get("request_nhanes_model"):
            for key, (label, _) in NHANES_INPUTS.items():
                value = clinical.get(key)
                st.write(label, "·", f"{value:g}" if value is not None else "Chưa nhập")
        for field, label in {
            "known_diabetes_type": "Type đã biết",
            "diagnosed_during_pregnancy": "Chẩn đoán trong thai kỳ",
            "age_at_diagnosis": "Tuổi lúc chẩn đoán",
            "bmi_at_diagnosis": "BMI lúc chẩn đoán",
            "autoantibodies": "Tự kháng thể đảo tụy",
            "c_peptide_status": "C-peptide",
            "age_years": "Tuổi hiện tại",
            "already_diagnosed": "Đã được chẩn đoán",
            **HISTORY,
        }.items():
            value = info[field]
            if value not in (None, "Chưa rõ", "Chưa xét nghiệm"):
                st.write(label, "·", answers[value] if isinstance(value, bool) else value)
    notice()
    return st.checkbox("Tôi đã kiểm tra các lựa chọn và đơn vị xét nghiệm.", key="confirm")


def go_to(step):
    st.session_state.step = step
    st.session_state.reveal_step = True
    st.session_state.pop("confirm", None)


def wizard(coordinator):
    state = st.session_state
    step = state.setdefault("step", 0)
    progress(step)
    with st.container(key="questions"):
        if step == 0:
            state.personal = personal()
        elif step == 1:
            state.health = health()
        elif step == 2:
            state.clinical, state.type_info = clinical_info()
        else:
            features = {**state.personal, **state.health}
            family = st.selectbox(
                "Phương pháp dự đoán",
                ["ml", "dl", "compare"],
                key="family",
                persist_state="page",
                format_func={
                    "ml": "Machine Learning",
                    "dl": "Deep Learning",
                    "compare": "So sánh ML và DL",
                }.__getitem__,
            )
            if family != "ml":
                st.caption(
                    "DL cần gói mới từ Colab. Khi so sánh, phần giải thích ưu tiên kết quả ML nếu có."
                )
            include_experiments = family == "compare" and st.checkbox(
                "So sánh thêm các mô hình nghiên cứu trong ZIP",
                key="include_experiments",
                help="Kết quả hiển thị riêng. Ba mạng nâng cao cần requirements-research.txt. Lần đầu có thể lâu hơn.",
            )
            graph = st.checkbox(
                "Dùng Neo4j cho đánh giá này",
                disabled=not state.use_db,
                help="Chỉ gửi mã chủ đề theo danh mục. Các mã có thể tiết lộ chủ đề sức khỏe bạn quan tâm.",
            )
            confirmed = review(features, state.clinical, state.type_info)
        error = st.empty()
        with st.container(
            key="actions",
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            if step:
                st.button(
                    "Quay lại",
                    key="back",
                    icon=":material/arrow_back:",
                    on_click=go_to,
                    args=(step - 1,),
                )
            else:
                notice(short=True)
            last = step == len(STEPS) - 1
            submit = st.button(
                "Phân tích" if last else "Tiếp tục",
                key="next",
                type="primary",
                icon=":material/arrow_forward:",
                icon_position="right",
            )
        if not submit:
            return
        if step == 0 and None in state.personal.values():
            error.warning("Vui lòng điền đủ nhóm tuổi, giới tính, BMI và trình độ học vấn.")
        elif not last:
            go_to(step + 1)
            st.rerun()
        elif not confirmed:
            error.warning("Vui lòng xác nhận thông tin trước khi phân tích.")
        else:
            with st.spinner("Đang phân tích dữ liệu…"):
                assessment = coordinator.assess(
                    features,
                    state.clinical,
                    state.type_info,
                    family=family,
                    include_experiments=include_experiments,
                    allow_graph=state.use_db and graph,
                )
            if assessment.get("errors"):
                error.error(" ".join(assessment["errors"]))
                return
            previous = state.setdefault("assessments", [])
            p = assessment.get("prediction")
            previous.append(
                {
                    "Lần": previous[-1]["Lần"] + 1 if previous else 1,
                    "Phương pháp": p["family"].upper() if p else "—",
                    "Điểm gộp (%)": round(100 * p["screening_score"], 1) if p else None,
                    "Cần xem lại": bool(assessment["conflicts"]),
                    "Số nguồn": len(assessment["evidence"]),
                }
            )
            del previous[:-10]
            state.latest_assessment = assessment
            state.step = len(STEPS)
            state.reveal_step = True
            st.rerun()
