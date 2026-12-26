"""Dashboard trình bày kết quả và chấm điểm thử.

Chạy: streamlit run app/dashboard.py

Chỉ đọc các bảng tổng hợp trong reports/tables và mô hình trong models/, không hiển thị dữ liệu
của từng người vay.
"""
from functools import partial

import altair as alt
import pandas as pd
import streamlit as st

from credit_risk.config import CONFIG
from credit_risk.formatting import vn, vn_pct
from credit_risk.monitoring import psi_level
from credit_risk.pipeline import CHAMPION, PLATFORM, challenger, read_table
from credit_risk.scoring import VERSION, score_applicant

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#dc3c3d"
INK, MUTED, GRAY, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
YEAR_RAMP = ["#84b9f3", "#519ced", "#2370cd", "#0f4a96"]
LEVEL_ICON = {"Ổn định": "🟢", "Cảnh báo": "🟡", "Báo động": "🔴"}
DECISION_ICON = {"Duyệt": "✅", "Thẩm định thêm": "🔎", "Từ chối": "⛔"}
REJECT_BELOW = min(CONFIG["scorecard"]["grades"].values())
INTEGER, TWO, THREE, FOUR = (partial(vn, digits=n) for n in (0, 2, 3, 4))
PERCENT = partial(vn_pct, digits=0)

st.set_page_config(page_title="Chấm điểm tín dụng", page_icon="📊", layout="wide")
load = st.cache_data(read_table)


# ------------------------------------------------------------------ Hàm dùng chung
def show(chart: alt.TopLevelMixin, height: int = 300) -> None:
    number = alt.NumberLocale(decimal=",", thousands=".", grouping=[3], currency=["", " USD"])
    chart = (chart.properties(height=height)
             .configure(locale=alt.Locale(number=number))
             .configure_view(strokeWidth=0)
             .configure_axis(domainColor=GRAY, gridColor=GRID, tickColor=GRAY, labelColor=MUTED, titleColor=MUTED,
                             titleFontWeight="normal", labelLimit=320, labelFlush=False)
             .configure_axisX(grid=False)
             .configure_legend(labelLimit=320))
    st.altair_chart(chart, width="stretch")


def reference_line(value: float, text: str, axis: str = "y") -> alt.LayerChart:
    """Đường tham chiếu đứt nét kèm nhãn."""
    data = pd.DataFrame({"value": [value], "text": [text]})
    line = alt.Chart(data).mark_rule(color=MUTED, strokeDash=[6, 4], strokeWidth=1.5).encode(**{axis: "value:Q"})
    other = {"x": alt.value(0)} if axis == "y" else {"y": alt.value(8)}
    label = alt.Chart(data).mark_text(color=MUTED, align="left", dx=4, dy=-6 if axis == "y" else 0).encode(
        **{axis: "value:Q"}, **other, text="text:N")
    return line + label


def show_table(df: pd.DataFrame, columns: dict, **kwargs) -> None:
    """columns: tên cột -> (tiêu đề, hàm định dạng hoặc None). Số viết kiểu Việt Nam nhưng vẫn sắp xếp được."""
    shown = df[list(columns)].set_axis([title for title, _ in columns.values()], axis=1)
    formats = {title: fmt for title, fmt in columns.values() if fmt}
    st.dataframe(shown.style.format(formats, na_rep="–"), hide_index=True, placeholder="–", **kwargs)


def names_axis() -> alt.Axis:
    return alt.Axis(labelColor=INK, labelOverlap=False)


# ------------------------------------------------------------------ Tổng quan
def page_overview() -> None:
    st.title("Chấm điểm tín dụng từ A đến Z")
    st.write("Dữ liệu: các khoản vay tiêu dùng thật của Prosper, giải ngân từ 7/2009 đến 3/2014. "
             "“Xấu” nghĩa là bị xoá nợ hoặc vỡ nợ trong 12 tháng đầu.")
    samples, by_quarter = load("sample_split").set_index("split"), load("sql_quy_mo_theo_quy")
    card = load("model_comparison").query("split == 'oot'").set_index("model").loc[CHAMPION]
    curve = load("cutoff_oot").query("cost_of_funds == 0.1").set_index("cutoff")
    latest = load("monitoring_health").query("version == @VERSION").iloc[-1]
    before, after = samples.loc["oot", "bad_rate"], curve.loc[REJECT_BELOW, "bad_rate"]

    cols = st.columns(4)
    cols[0].metric("Khoản vay đã phân tích", INTEGER(samples["n_loans"].sum()))
    cols[1].metric("AUC của scorecard", THREE(card["auc"]), f"95%: {THREE(card['auc_low'])} – {THREE(card['auc_high'])}",
                   delta_color="off", delta_arrow="off",
                   help="Đo trên các khoản vay giải ngân từ 7/2012 đến 3/2013, sau thời điểm xây mô hình.")
    cols[2].metric("Tỷ lệ xấu nếu từ chối hạng E", vn_pct(after), f"{vn(100 * (after - before))} điểm %", delta_color="inverse")
    cols[3].metric(f"PSI điểm số {latest['quarter']}", TWO(latest["score_psi"]), psi_level(latest["score_psi"]),
                   delta_color="off", delta_arrow="off", help="Đo mức lệch của khách mới so với lúc xây mô hình. Trên 0,10 là cảnh báo, trên 0,25 là báo động.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Số khoản vay theo quý")
        show(alt.Chart(by_quarter).mark_bar(color=BLUE, cornerRadiusEnd=4, size=16).encode(
            x=alt.X("quarter:N", title=None), y=alt.Y("n_loans:Q", title=None, axis=alt.Axis(format=",.0f")),
            tooltip=[alt.Tooltip("quarter:N", title="Quý"), alt.Tooltip("n_loans:Q", title="Số khoản vay", format=",.0f"),
                     alt.Tooltip("avg_loan:Q", title="Khoản vay bình quân (USD)", format=",.0f"),
                     alt.Tooltip("avg_rate_pct:Q", title="Lãi suất bình quân (%)", format=".1f")]))
    with right:
        st.subheader("Tỷ lệ xấu theo quý giải ngân")
        known = by_quarter.dropna(subset=["bad_rate_pct"]).assign(rate=lambda d: d["bad_rate_pct"] / 100)
        show(alt.Chart(known).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True, color=BLUE)).encode(
            x=alt.X("quarter:N", title=None), y=alt.Y("rate:Q", title=None, axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 0.1])),
            tooltip=[alt.Tooltip("quarter:N", title="Quý"), alt.Tooltip("rate:Q", title="Tỷ lệ xấu", format=".1%"),
                     alt.Tooltip("n_loans:Q", title="Số khoản vay", format=",.0f")]))

    st.subheader("Tỷ lệ xấu luỹ kế theo tuổi khoản vay (vintage)")
    vintage = load("sql_vintage_theo_nam").query("vintage <= 2012").assign(rate=lambda d: d["cum_bad_rate_pct"] / 100)
    lines = alt.Chart(vintage).mark_line(strokeWidth=2).encode(
        x=alt.X("months_on_book:Q", title="Số tháng kể từ ngày giải ngân"), y=alt.Y("rate:Q", title=None, axis=alt.Axis(format=".0%")),
        color=alt.Color("vintage:N", title="Năm giải ngân", scale=alt.Scale(range=YEAR_RAMP)),
        tooltip=[alt.Tooltip("vintage:N", title="Năm giải ngân"), alt.Tooltip("months_on_book:Q", title="Tháng thứ"),
                 alt.Tooltip("rate:Q", title="Tỷ lệ xấu luỹ kế", format=".1%")])
    show(lines + reference_line(CONFIG["target"]["performance_months"], "Cửa sổ quan sát 12 tháng", axis="x"), height=340)


# ------------------------------------------------------------------ Chấm điểm
FORM = [      # biến, nhãn, nhỏ nhất, lớn nhất, giá trị mẫu, bước nhảy
    ("monthly_income", "Thu nhập tháng (USD)", 0, 100_000, 4500, 100),
    ("loan_amount", "Số tiền muốn vay (USD)", 500, 50_000, 6000, 500),
    ("credit_score", "Điểm tín dụng bureau", 300, 900, 700, 10),
    ("available_bankcard_credit", "Hạn mức thẻ còn trống (USD)", 0, 500_000, 3000, 500),
    ("open_lines", "Số dòng tín dụng đang mở", 0, 60, 8, 1),
    ("total_lines_7y", "Tổng dòng tín dụng 7 năm", 0, 130, 24, 1),
    ("inquiries_6m", "Số lần hỏi vay 6 tháng", 0, 30, 1, 1),
    ("total_inquiries", "Tổng số lần hỏi vay", 0, 80, 4, 1),
    ("trades_opened_6m", "Số khoản mở mới 6 tháng", 0, 20, 1, 1),
    ("amount_delinquent", "Số tiền đang trễ hạn (USD)", 0, 500_000, 0, 100),
]


def page_score() -> None:
    st.title("Chấm điểm một khách hàng")
    form, answer = st.columns([4, 5], gap="large")
    with form:
        applicant = {}
        for i in range(0, len(FORM), 2):
            for col, (name, label, low, high, value, step) in zip(st.columns(2), FORM[i:i + 2]):
                applicant[name] = col.number_input(label, low, high, value, step)
        if st.checkbox("Chứng minh được thu nhập", True):
            applicant["dti"] = st.slider("Nợ phải trả/thu nhập (DTI)", 0, 100, 22, format="%d%%") / 100
        if st.checkbox("Đã từng vay ở đây"):
            a, b = st.columns(2)
            borrowed = a.number_input("Tổng gốc đã vay (USD)", 1000, 100_000, 5000, 500)
            applicant["prior_principal_borrowed"] = borrowed
            applicant["prior_principal_outstanding"] = b.number_input("Gốc còn nợ (USD)", 0, borrowed, 1000, 500)

    result = score_applicant(applicant)
    with answer:
        cols = st.columns([2, 3, 2])
        cols[0].metric("Điểm", result["score"])
        cols[1].metric("Xác suất vỡ nợ", vn_pct(result["pd"]), help="Trong 12 tháng đầu")
        cols[2].metric("Hạng", result["grade"])
        st.markdown(f"### {DECISION_ICON[result['decision']]} {result['decision']}")
        st.caption("Vì sao có điểm này? Mỗi thanh là số điểm cộng hoặc trừ so với một khách có rủi ro trung bình.")
        factors = pd.DataFrame(result["factors"]).assign(name=lambda d: d["label"] + ": " + d["bin"],
                                                         kind=lambda d: d["effect"].ge(0).map({True: "Cộng điểm", False: "Trừ điểm"}))
        colors = alt.Scale(domain=["Cộng điểm", "Trừ điểm"], range=[BLUE, RED])
        show(alt.Chart(factors).mark_bar(cornerRadiusEnd=4, size=16).encode(
            y=alt.Y("name:N", title=None, sort=list(factors.sort_values("effect")["name"]), axis=names_axis()),
            x=alt.X("effect:Q", title="Điểm cộng hoặc trừ", axis=alt.Axis(grid=True, tickMinStep=1)),
            color=alt.Color("kind:N", title=None, scale=colors, legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("label:N", title="Biến"), alt.Tooltip("bin:N", title="Khách thuộc nhóm"),
                     alt.Tooltip("effect:Q", title="Cộng/trừ", format="+d")]), height=430)


# ------------------------------------------------------------------ Mô hình
def page_model() -> None:
    st.title("Chất lượng mô hình")
    comparison = load("model_comparison").query("split == 'oot'").sort_values("auc", ascending=False)
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("AUC trên khoản vay tương lai (OOT)")
        base = alt.Chart(comparison).encode(y=alt.Y("model:N", title=None, sort=list(comparison["model"]), axis=names_axis()))
        x = alt.X("auc_low:Q", title="AUC và khoảng tin cậy 95%", scale=alt.Scale(zero=False), axis=alt.Axis(grid=True, format=".2f", tickCount=5))
        tip = [alt.Tooltip("model:N", title="Mô hình"), alt.Tooltip("auc:Q", title="AUC", format=".3f"),
               alt.Tooltip("auc_low:Q", title="Cận dưới 95%", format=".3f"), alt.Tooltip("auc_high:Q", title="Cận trên 95%", format=".3f")]
        show(base.mark_rule(color=GRAY, strokeWidth=2).encode(x=x, x2="auc_high:Q")
             + base.mark_circle(color=BLUE, size=120, opacity=1).encode(x="auc:Q", tooltip=tip)
             + base.mark_text(dy=-13, color=INK).encode(x="auc:Q", text=alt.Text("auc:Q", format=".3f")), height=330)
    with right:
        st.subheader("Đường ROC")
        names = [CHAMPION, challenger(), PLATFORM]
        curves = load("roc_curves").query("model in @names")
        diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=MUTED, strokeDash=[6, 4], strokeWidth=1.5)
        show(diagonal.encode(x="x:Q", y="y:Q") + alt.Chart(curves).mark_line(strokeWidth=2).encode(
            x=alt.X("fpr:Q", title="Tỷ lệ khách tốt bị báo nhầm", axis=alt.Axis(format=".0%", tickCount=5)),
            y=alt.Y("tpr:Q", title="Tỷ lệ khách xấu bắt được", axis=alt.Axis(format=".0%", tickCount=5)),
            color=alt.Color("model:N", title=None, sort=names, scale=alt.Scale(domain=names, range=[BLUE, ORANGE, AQUA]), legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("model:N", title="Mô hình"), alt.Tooltip("fpr:Q", title="Báo nhầm", format=".0%"),
                     alt.Tooltip("tpr:Q", title="Bắt được", format=".0%")]), height=330)
    show_table(comparison, {"model": ("Mô hình", None), "auc": ("AUC", THREE), "gini": ("Gini", THREE), "ks": ("KS", THREE),
                            "pr_auc": ("PR-AUC", THREE), "brier": ("Brier", FOUR)})

    st.subheader("Thử mức cắt điểm")
    a, b = st.columns([3, 1], gap="large")
    cutoff = a.slider("Từ chối khách có điểm dưới", 440, 700, REJECT_BELOW, 10)
    cost = b.selectbox("Chi phí vốn giả định", [0.0, 0.05, 0.10, 0.15], index=2, format_func=lambda v: f"{v:.0%} mỗi năm")
    curve = load("cutoff_oot")
    curve = curve[(curve["cost_of_funds"] - cost).abs() < 1e-9].assign(profit=lambda d: d["economic_profit"] / 1e6)
    everyone, chosen = curve.iloc[0], curve.set_index("cutoff").loc[cutoff]
    cols = st.columns(4)
    cols[0].metric("Tỷ lệ duyệt", vn_pct(chosen["approval_rate"]))
    cols[1].metric("Tỷ lệ xấu của khách được duyệt", vn_pct(chosen["bad_rate"]),
                   f"{vn(100 * (chosen['bad_rate'] - everyone['bad_rate']))} điểm %", delta_color="inverse")
    cols[2].metric("Số khoản xấu tránh được", vn_pct(chosen["bad_avoided"]))
    cols[3].metric("Lợi nhuận (triệu USD)", TWO(chosen["profit"]), f"{TWO(chosen['profit'] - everyone['profit'])} so với duyệt hết",
                   help="Tiền thu về trừ tiền giải ngân và chi phí vốn, tính trên tập OOT")
    st.caption("Lợi nhuận sau chi phí vốn (triệu USD) theo mức cắt")
    top, bottom = curve["profit"].max(), min(curve["profit"].min(), 0)
    show(alt.Chart(curve).mark_line(color=BLUE, strokeWidth=2).encode(
        x=alt.X("cutoff:Q", title="Điểm tối thiểu để duyệt", scale=alt.Scale(domain=[440, 700]), axis=alt.Axis(tickCount=14)),
        y=alt.Y("profit:Q", title=None, scale=alt.Scale(domain=[bottom, top + 0.25 * (top - bottom)])),
        tooltip=[alt.Tooltip("cutoff:Q", title="Mức cắt"), alt.Tooltip("profit:Q", title="Lợi nhuận (triệu USD)", format=".2f"),
                 alt.Tooltip("approval_rate:Q", title="Tỷ lệ duyệt", format=".0%"), alt.Tooltip("bad_rate:Q", title="Tỷ lệ xấu", format=".1%")])
         + reference_line(cutoff, f"Đang chọn {cutoff}", axis="x"), height=260)

    st.subheader(f"Bảng điểm {VERSION}")
    show_table(load(f"scorecard_{VERSION}_points"), {
        "label": ("Biến", None), "bin": ("Nhóm giá trị", None), "share": ("Tỷ trọng", vn_pct), "bad_rate": ("Tỷ lệ xấu", vn_pct),
        "woe": ("WoE", TWO), "points": ("Điểm", INTEGER)}, height=420)


# ------------------------------------------------------------------ Phân khúc
PROFILE_ROWS = {
    "monthly_income": ("Thu nhập tháng (USD)", INTEGER), "credit_score": ("Điểm tín dụng bureau", INTEGER),
    "credit_age_years": ("Số năm có tín dụng", INTEGER), "open_lines": ("Số dòng tín dụng đang mở", INTEGER),
    "bankcard_utilization": ("Đã dùng bao nhiêu hạn mức thẻ", PERCENT), "delinquencies_7y": ("Số lần trễ hạn trong 7 năm", INTEGER),
    "loan_amount": ("Số tiền vay (USD)", INTEGER), "prior_loans": ("Số lần vay trước *", vn),
    "homeowner": ("Tỷ lệ sở hữu nhà *", PERCENT), "borrower_rate": ("Lãi suất *", vn_pct),
}


def page_segments() -> None:
    st.title("Phân khúc khách hàng")
    profile = load("segment_profile")
    for col, field, title in zip(st.columns(2, gap="large"), ["share", "bad_rate"], ["Tỷ trọng số khoản vay", "Tỷ lệ xấu 12 tháng"]):
        with col:
            st.subheader(title)
            base = alt.Chart(profile).encode(
                y=alt.Y("segment:N", title=None, sort=list(profile["segment"]), axis=names_axis()),
                x=alt.X(f"{field}:Q", axis=None, scale=alt.Scale(domain=[0, 1.15 * profile[field].max()])),      # chừa chỗ cho nhãn
                tooltip=[alt.Tooltip("segment:N", title="Phân khúc"), alt.Tooltip(f"{field}:Q", title=title, format=".1%")])
            show(base.mark_bar(color=BLUE, cornerRadiusEnd=4, size=20)
                 + base.mark_text(align="left", dx=5, color=INK).encode(text=alt.Text(f"{field}:Q", format=".1%")), height=240)
    st.subheader("Chân dung từng phân khúc")
    portrait = pd.DataFrame({row["segment"]: [fmt(row[c]) for c, (_, fmt) in PROFILE_ROWS.items()] for _, row in profile.iterrows()},
                            index=pd.Index([title for title, _ in PROFILE_ROWS.values()], name="Đặc điểm"))
    st.table(portrait)
    st.caption("Giá trị là trung vị; các dòng có dấu * là trung bình. Các nhóm nằm liền nhau chứ không tách rời, "
               "nên dùng để hiểu khách và thiết kế sản phẩm, không dùng thay điểm tín dụng.")


# ------------------------------------------------------------------ Giám sát
VERSION_NAMES = {"v1": "v1 (có biến hỏng)", "v2": "v2 (đã thay biến)"}
SOURCE_FIELDS = {"score_change_filled_pct": "Thay đổi điểm so với lần vay trước", "outstanding_filled_pct": "Dư nợ gốc của khoản vay cũ"}


def page_monitoring() -> None:
    st.title("Giám sát sau triển khai")
    health, drift, alerts, rule = load("monitoring_health"), load("monitoring_drift"), load("monitoring_alerts"), CONFIG["monitoring"]
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("PSI của điểm số")
        show(alt.Chart(health.assign(name=health["version"].map(VERSION_NAMES))).mark_line(
            strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True)).encode(
            x=alt.X("quarter:N", title=None), y=alt.Y("score_psi:Q", title=None, scale=alt.Scale(domain=[0, 0.4])),
            color=alt.Color("name:N", title=None, scale=alt.Scale(domain=list(VERSION_NAMES.values()), range=[ORANGE, BLUE]), legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("name:N", title="Phiên bản"), alt.Tooltip("quarter:N", title="Quý"), alt.Tooltip("score_psi:Q", title="PSI", format=".3f")])
             + reference_line(rule["psi_warning"], f"Cảnh báo {TWO(rule['psi_warning'])}")
             + reference_line(rule["psi_alert"], f"Báo động {TWO(rule['psi_alert'])}"), height=330)
    with right:
        st.subheader("Nguồn dữ liệu đứt từ 9/2013")
        filled = load("sql_ty_le_co_du_lieu_theo_thang").melt("month", list(SOURCE_FIELDS), "field", "pct").assign(
            field=lambda d: d["field"].map(SOURCE_FIELDS), pct=lambda d: d["pct"] / 100)
        show(alt.Chart(filled).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True)).encode(
            x=alt.X("month:N", title=None), y=alt.Y("pct:Q", title="Tỷ lệ khách cũ có dữ liệu", axis=alt.Axis(format=".0%", tickCount=5)),
            color=alt.Color("field:N", title=None, scale=alt.Scale(domain=list(SOURCE_FIELDS.values()), range=[ORANGE, BLUE]), legend=alt.Legend(orient="top", columns=1, labelLimit=260)),
            tooltip=[alt.Tooltip("field:N", title="Trường"), alt.Tooltip("month:N", title="Tháng"), alt.Tooltip("pct:Q", title="Có dữ liệu", format=".0%")]), height=330)
    st.write("Điểm của v1 vào vùng báo động vì trường “thay đổi điểm so với lần vay trước” gần như ngừng được cấp từ tháng 10/2013. "
             "v2 thay biến đó bằng tỷ lệ gốc cũ đã trả, lấy từ dữ liệu nội bộ nên không bị đứt.")

    version = st.radio("Xem chi tiết phiên bản", list(VERSION_NAMES), index=1, format_func=VERSION_NAMES.get, horizontal=True)
    st.subheader("PSI từng biến")
    part = drift[drift["version"] == version]
    order = list(part.groupby("label")["psi"].max().sort_values(ascending=False).index)
    cells = alt.Chart(part).encode(x=alt.X("quarter:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("label:N", title=None, sort=order, axis=names_axis()))
    ramp = alt.Scale(domain=[0, 0.25, 0.5], clamp=True, range=["#ffffff", "#84b9f3", "#0e3d7e"], interpolate="rgb")
    show(cells.mark_rect(stroke="white", strokeWidth=2).encode(color=alt.Color("psi:Q", title="PSI", scale=ramp),
                                                               tooltip=[alt.Tooltip("label:N", title="Biến"), alt.Tooltip("quarter:N", title="Quý"),
                                                                        alt.Tooltip("psi:Q", title="PSI", format=".3f")])
         + cells.mark_text().encode(text=alt.Text("psi:Q", format=".2f"),
                                    color=alt.condition("datum.psi > 0.35", alt.value("white"), alt.value(INK))), height=400)

    st.subheader("Cảnh báo cần xử lý")
    table = alerts[alerts["version"] == version].sort_values("quarter", ascending=False, kind="stable")
    show_table(table.assign(level=[f"{LEVEL_ICON[v]} {v}" for v in table["level"]]), {
        "quarter": ("Quý", None), "level": ("Mức", None), "metric": ("Chỉ số", None), "value": ("Giá trị", TWO), "action": ("Việc cần làm", None)},
        height=35 * (len(table) + 1) + 3)


st.navigation([
    st.Page(page_overview, title="Tổng quan", icon=":material/dashboard:", default=True),
    st.Page(page_score, title="Chấm điểm khách", icon=":material/calculate:", url_path="cham-diem"),
    st.Page(page_model, title="Mô hình", icon=":material/query_stats:", url_path="mo-hinh"),
    st.Page(page_segments, title="Phân khúc", icon=":material/groups:", url_path="phan-khuc"),
    st.Page(page_monitoring, title="Giám sát", icon=":material/monitoring:", url_path="giam-sat"),
]).run()
