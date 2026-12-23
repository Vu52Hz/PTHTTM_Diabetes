"""Shared visual components for the Vietnamese Streamlit interface."""

from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st

from .agents import CoordinatorAgent
from .config import CLASS_LABELS, MODEL_PATH, TYPE_MODEL_PATH

ASSETS = Path(__file__).parent
NAV = {
    "assess": ":material/assignment_turned_in: Đánh giá",
    "chat": ":material/forum: Hỏi đáp",
    "guide": ":material/menu_book: Hướng dẫn",
    "research": ":material/science: Nghiên cứu",
}
STEPS = ["Thông tin cơ bản", "Sức khỏe & lối sống", "Xét nghiệm", "Xác nhận"]
ICONS = {
    "user": '<circle cx="12" cy="7" r="4"/><path d="M4 21v-2a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v2"/>',
    "health": '<path d="M12 21 3 12C-3 5 6-1 12 5 18-1 27 5 21 12Z M4 11h4l2-3 3 7 2-4h5"/>',
    "lab": '<path d="M8 3h8m-6 0v7l-6 9q-1 2 2 2h12q3 0 2-2l-6-9V3M8 14h8"/>',
    "check": '<path d="M5 12l5 5L20 7"/>',
    "report": '<rect x="4" y="4" width="16" height="18" rx="3"/><rect x="8" y="2" width="8" height="5" rx="2" fill="#ecf5ff"/><path d="m8 14 3 3 5-6"/>',
    "shield": '<path d="m12 2 8 3v6q0 7-8 11-8-4-8-11V5z"/><path d="m8.5 11.5 2.5 2.5 5-5"/>',
    "info": '<circle cx="12" cy="12" r="9.5"/><path d="M12 11v5M12 7.5v.2"/>',
    "chat": '<path d="M21 12a9 9 0 0 1-13 8l-5 1 1-5a9 9 0 1 1 17-4ZM8 10h8m-8 4h5"/>',
    "book": '<path d="M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14"/>',
    "chart": '<path d="M4 3v17h17M9 15v-5m5 5V5m5 10v-3"/>',
    "pulse": '<path d="M1 12h5l4-9 4 18 4-9h5"/>',
}


def icon(name):
    color = {"pulse": "#86f4fa", "shield": "#029c8e", "check": "#ffffff"}.get(name, "#0964de")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="COLOR" '
        'stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f"{ICONS[name]}</svg>"
    ).replace("COLOR", color)
    data = b64encode(svg.encode()).decode()
    return f'<img class="gc-icon" width="24" height="24" alt="" src="data:image/svg+xml;base64,{data}">'


def artwork(name):
    # Streamlit serves static SVG as plain text. Embed our small local vectors as images.
    data = b64encode((ASSETS.parent / "static" / f"{name}.svg").read_bytes()).decode()
    return f'<img class="gc-{name}" src="data:image/svg+xml;base64,{data}" alt="">'


LOGO = f"""
<div class="gc-brand">
  {artwork("heart")}
  <span>Gluco<b>Care</b></span>
</div>
"""


def clear_session():
    if "coordinator" in st.session_state:
        st.session_state.coordinator.close()
    st.session_state.clear()
    # Also update controls that stay mounted across the reset in the browser.
    st.session_state.update(use_db=False, embed=False, groq=False, navigation="assess")
    st.session_state.update(Age=None, Sex=None, BMI=None, Education=None)


def header():
    state = st.session_state
    state.setdefault("navigation", "assess")
    st.html(ASSETS / "interface.css")
    with st.container(
        key="topbar",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.html(LOGO, width="content")
        page = st.segmented_control(
            "Điều hướng",
            list(NAV),
            format_func=NAV.__getitem__,
            required=True,
            key="navigation",
            label_visibility="collapsed",
            wrap=False,
        )
        with st.popover("Cài đặt", icon=":material/settings:", key="settings"):
            st.markdown("**Dữ liệu và quyền riêng tư**")
            use_db = st.toggle(
                "Kết nối Neo4j",
                key="use_db",
                help="Cho phép gửi truy vấn tra cứu đến máy chủ Neo4j đã cấu hình.",
            )
            embed = st.toggle(
                "Tìm theo nghĩa bằng Gemini",
                key="embed",
                help="Gửi câu hỏi và có thể cả kho tài liệu để tạo vector.",
            )
            groq = st.toggle(
                "Chọn câu trả lời bằng Groq",
                key="groq",
                help="Gửi câu hỏi hiện tại và các trích đoạn. Không gửi hồ sơ hoặc lịch sử.",
            )
            st.caption("Tắt cả ba để xử lý trên máy. Không nhập thông tin định danh.")
            if state.get("db_mode") != use_db or "coordinator" not in state:
                if "coordinator" in state:
                    state.coordinator.close()
                state.coordinator = CoordinatorAgent(use_neo4j=use_db)
                state.db_mode = use_db
            coordinator = state.coordinator
            st.divider()
            st.markdown("**Trạng thái hệ thống**")
            st.write("BRFSS · " + ("Có tệp mô hình" if MODEL_PATH.is_file() else "Chưa nạp"))
            st.write("NHIS · " + ("Có tệp mô hình" if TYPE_MODEL_PATH.is_file() else "Chờ huấn luyện"))
            st.write(f"Kho cục bộ · {len(coordinator.kb.chunks)} đoạn")
            st.caption(coordinator.kb.neo4j_status)
            st.caption(coordinator.kb.index.status)
            if embed:
                st.caption(coordinator.kb.embedding_status)
            if groq and not coordinator.llm.enabled:
                st.caption("Chưa cấu hình Groq. Dùng đoạn trích tại máy.")
            st.button(
                "Xóa dữ liệu phiên",
                key="clear_session",
                icon=":material/delete_outline:",
                on_click=clear_session,
                width="stretch",
            )
    return page, coordinator


def banner(page):
    titles = {
        "assess": (
            "Đánh giá nguy cơ",
            "đái tháo đường",
            "Khảo sát sức khỏe dành cho người từ 18 tuổi.",
        ),
        "chat": ("Hỏi đáp về", "đái tháo đường", "Tìm câu trả lời và đối chiếu tài liệu gốc."),
        "guide": ("Hướng dẫn đọc", "kết quả đánh giá", "Hiểu ý nghĩa và giới hạn của từng kết quả."),
        "research": (
            "Góc nghiên cứu",
            "và thực hành",
            "Khám phá mô hình, nguồn tri thức và kết quả kiểm thử.",
        ),
        "result": ("Kết quả đánh giá", "sức khỏe", "Thông tin từ lần phân tích gần nhất của bạn."),
    }
    first, second, subtitle = titles[page]
    st.html(f"""
    <section class="gc-hero">
      <img class="gc-photo" src="app/static/consultation.jpg" alt="" />
      {artwork("swoosh")}
      {artwork("trace")}
      <i class="gc-cross gc-a"></i><i class="gc-cross gc-b"></i><i class="gc-cross gc-c"></i>
      <div class="gc-hero-copy">
        <div class="gc-kicker">{icon("pulse")} Sức khỏe chủ động</div>
        <h1>{first}<br>{second}</h1>
        <p>{subtitle}</p>
      </div>
    </section>""")


def progress(step):
    items = []
    for i, text in enumerate(STEPS):
        status = "current" if step == i else "done" if i < step else "pending"
        number = icon("check") if i < step else i + 1
        current = 'aria-current="step"' if i == step else ""
        items.append(f'<li class="{status}" {current}><span>{number}</span>{text}</li>')
    st.html('<ol class="gc-steps" aria-label="Các bước đánh giá">' + "".join(items) + "</ol>")


def section(name, title, note=""):
    extra = f'<span class="gc-private">{icon("shield")}{escape(note)}</span>' if note else ""
    st.html(f'<div class="gc-heading"><span>{icon(name)}</span><h2>{escape(title)}</h2>{extra}</div>')


def notice(short=False):
    text = (
        "Chỉ dùng để tham khảo, không thay thế chẩn đoán y khoa."
        if short
        else "Kết quả chỉ phục vụ nghiên cứu. Không tự chẩn đoán, chọn thuốc hoặc đổi liều dựa trên ứng dụng."
    )
    st.html(f'<div class="gc-notice">{icon("info")}<span>{text}</span></div>')


def score_chart(probabilities):
    """Keep survey labels readable in narrow columns, including on phones."""
    bars = []
    for index, value in sorted(probabilities.items()):
        label = escape(CLASS_LABELS[index].removesuffix(" (nhãn khảo sát)"))
        bars.append(
            f'<div><div class="gc-score"><span>{label}</span><b>{value:.1%}</b></div>'
            f'<div class="gc-track"><div style="width:{value:.3%}"></div></div></div>'
        )
    st.html('<div class="gc-scores"><strong>Điểm theo nhãn khảo sát</strong>' + "".join(bars) + "</div>")


def reveal_step():
    """After navigating a long form, show the next section from its heading."""
    if st.session_state.pop("reveal_step", False):
        # A distinct marker re-runs the static script on consecutive transitions.
        # Never interpolate profile or chat text into this element.
        st.html(
            f'<script data-step="{int(st.session_state.step)}">'
            + """
              requestAnimationFrame(() => {
                const panel = document.querySelector(".st-key-panel");
                if (panel && panel.getBoundingClientRect().top < 0)
                  panel.scrollIntoView({block: "start"});
              });
            </script>
        """,
            unsafe_allow_javascript=True,
        )
