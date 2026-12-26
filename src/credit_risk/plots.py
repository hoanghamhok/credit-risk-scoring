"""Biểu đồ dùng chung cho notebook và README. Mỗi hàm nhận bảng số liệu và trả về một Figure."""
import matplotlib

matplotlib.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "figure.dpi": 110, "savefig.dpi": 150,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "axes.titlelocation": "left",
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": "#191919", "axes.titlepad": 12,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
    "xtick.color": "#666666", "ytick.color": "#666666", "xtick.major.size": 0, "ytick.major.size": 0,
    "text.color": "#191919", "legend.frameon": False, "legend.labelcolor": "#666666", "lines.linewidth": 2,
    "axes.formatter.use_locale": False,
})
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

from .formatting import vn, vn_pct  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"     # 3 màu đầu của bảng màu đã kiểm định cho người mù màu
GRAY, INK, MUTED = "#c2c2c2", "#191919", "#666666"
RAMP = ["#84b9f3", "#519ced", "#2370cd", "#0f4a96"]      # một sắc, nhạt đến đậm, cho dữ liệu có thứ tự
HEAT = LinearSegmentedColormap.from_list("heat", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])


def _pct(digits=0) -> FuncFormatter:
    return FuncFormatter(lambda v, _: vn_pct(v, digits))


def _threshold(ax, y, text, x=1.0):
    ax.axhline(y, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                ha="right", va="bottom", color=MUTED, fontsize=9)


def portfolio(by_quarter: pd.DataFrame) -> plt.Figure:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"hspace": 0.38})
    top.bar(by_quarter["quarter"], by_quarter["n_loans"], color=BLUE, width=0.55)
    growth = by_quarter["n_loans"].max() / by_quarter["n_loans"].iloc[0]
    top.set_title(f"Số khoản vay mỗi quý tăng {growth:.0f} lần trong hơn 4 năm")
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 0)))
    bottom.plot(by_quarter["quarter"], by_quarter["bad_rate_pct"] / 100, color=BLUE, marker="o", markersize=5)
    bottom.set_title("Tỷ lệ xấu 12 tháng đạt đỉnh năm 2011 rồi giảm")
    bottom.yaxis.set_major_formatter(_pct())
    bottom.set_ylim(0, 0.1)
    bottom.tick_params(axis="x", rotation=45)
    bottom.set_xlabel("Quý giải ngân (từ quý 1/2013 chưa đủ 12 tháng để kết luận cả quý)")
    return fig


def vintage(df: pd.DataFrame, window=12) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4.4))
    years = [y for y in sorted(df["vintage"].unique()) if (df["vintage"] == y).sum() >= window]
    for year, color in zip(years, RAMP):
        part = df[df["vintage"] == year]
        ax.plot(part["months_on_book"], part["cum_bad_rate_pct"] / 100, color=color)
        end = part.iloc[-1]
        ax.annotate(str(year), (end["months_on_book"], end["cum_bad_rate_pct"] / 100), xytext=(5, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.axvline(window, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
    ax.annotate(f"Cửa sổ quan sát: {window} tháng", (window, 0.168), xytext=(6, 0), textcoords="offset points", color=MUTED, fontsize=9)
    ax.set(title="Khoản vay năm 2011 và 2012 vỡ nợ nhanh hơn hẳn 2009 và 2010", xlabel="Số tháng kể từ ngày giải ngân",
           ylabel="Tỷ lệ xấu luỹ kế", xlim=(0, 38), ylim=(0, 0.175))
    ax.yaxis.set_major_formatter(_pct())
    return fig


def iv_ranking(log: pd.DataFrame, top=20) -> plt.Figure:
    df = log.sort_values("iv", ascending=False).head(top).iloc[::-1]
    kept = df["decision"] == "Giữ lại"
    fig, ax = plt.subplots(figsize=(8, 0.29 * len(df) + 1.2))
    ax.barh(df["label"], df["iv"], color=np.where(kept, BLUE, GRAY), height=0.62)
    ax.grid(axis="x")
    ax.grid(visible=False, axis="y")
    ax.axvline(0.02, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
    ax.set(title="Thu nhập và điểm tín dụng là hai biến mạnh nhất", xlabel="Information Value (đường đứt: ngưỡng dùng được 0,02)")
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 2)))
    ax.tick_params(axis="y", labelcolor=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GRAY)]
    ax.legend(handles, ["Giữ lại trong scorecard", "Bị loại"], loc="lower right")
    return fig


def bad_rate_by_bin(points: pd.DataFrame, average: float, columns=3) -> plt.Figure:
    features = list(dict.fromkeys(points["feature"]))
    rows = int(np.ceil(len(features) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.1 * columns, 2.7 * rows), sharey=True, gridspec_kw={"hspace": 0.75, "wspace": 0.1})
    for ax, feature in zip(axes.flat, features):
        t = points[points["feature"] == feature]
        ax.bar(t["bin"], t["bad_rate"], color=BLUE, width=0.55)
        ax.axhline(average, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
        ax.set_title(t["label"].iloc[0], fontsize=10.5)
        ax.set_xlim(-0.6, max(5.6, len(t) - 0.4))      # cột dày như nhau dù số nhóm khác nhau
        ax.tick_params(axis="x", labelsize=8, rotation=25)
        ax.yaxis.set_major_formatter(_pct())
    for ax in list(axes.flat)[len(features):]:
        ax.set_visible(False)
    return fig


def score_distribution(score: pd.Series, y: pd.Series) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    edges = np.arange(440, 801, 10)
    for value, color, label in [(0, BLUE, "Khách tốt"), (1, ORANGE, "Khách xấu")]:
        share, _ = np.histogram(score[y == value], edges)
        share = share / share.sum()
        ax.plot(edges[:-1] + 5, share, color=color, label=label)
        ax.fill_between(edges[:-1] + 5, share, color=color, alpha=0.1, linewidth=0)
    ax.set(title="Khách xấu lệch hẳn về phía điểm thấp", xlabel="Điểm tín dụng (scorecard)", ylabel="Tỷ trọng trong từng nhóm", ylim=(0, None))
    ax.yaxis.set_major_formatter(_pct())
    ax.legend(loc="upper right")
    return fig


def grades(table: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = {"train": "Train", "test": "Test", "oot": "Ngoài thời gian (OOT)"}
    for i, (split, color) in enumerate(zip(names, (GRAY, BLUE, ORANGE))):
        part = table[table["split"] == split].sort_values("grade")
        x = np.arange(len(part)) + (i - 1) * 0.25
        ax.bar(x, part["bad_rate"], width=0.22, color=color, label=names[split])
        if split == "oot":
            for xi, v in zip(x, part["bad_rate"]):
                ax.annotate(vn_pct(v), (xi, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(5), ["A\n(từ 660)", "B\n(630–659)", "C\n(600–629)", "D\n(570–599)", "E\n(dưới 570)"])
    ax.set_title("Tỷ lệ xấu tăng đều theo hạng, trên cả dữ liệu tương lai")
    ax.yaxis.set_major_formatter(_pct())
    ax.legend(loc="upper left")
    return fig


def roc(curves: pd.DataFrame, comparison: pd.DataFrame, models: list[str]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    auc = comparison[comparison["split"] == "oot"].set_index("model")["auc"]
    for name, color in zip(models, (BLUE, ORANGE, AQUA)):
        part = curves[curves["model"] == name]
        ax.plot(part["fpr"], part["tpr"], color=color, label=f"{name} (AUC {vn(auc[name], 3)})")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
    ax.annotate("Đoán ngẫu nhiên", (0.62, 0.57), color=MUTED, fontsize=9, rotation=43)
    ax.set(title="Đường ROC trên tập ngoài thời gian", xlabel="Tỷ lệ khách tốt bị báo nhầm", ylabel="Tỷ lệ khách xấu bắt được",
           xlim=(0, 1), ylim=(0, 1.01))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(_pct())
    ax.legend(loc="lower right")
    return fig


def auc_comparison(comparison: pd.DataFrame) -> plt.Figure:
    df = comparison[comparison["split"] == "oot"].sort_values("auc")
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.hlines(df["model"], df["auc_low"], df["auc_high"], color=GRAY, linewidth=2)
    ax.plot(df["auc"], df["model"], "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
    for name, value in zip(df["model"], df["auc"]):
        ax.annotate(vn(value, 3), (value, name), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9.5)
    ax.grid(axis="x")
    ax.grid(visible=False, axis="y")
    ax.tick_params(axis="y", labelcolor=INK)
    ax.margins(y=0.14)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 2)))
    ax.set(title="Ba mô hình học máy dẫn đầu, scorecard nhỉnh hơn mô hình của nền tảng", xlabel="AUC trên tập OOT, vạch xám là khoảng tin cậy 95%")
    return fig


def calibration(bands: pd.DataFrame) -> plt.Figure:
    names = list(dict.fromkeys(bands["model"]))
    fig, axes = plt.subplots(1, len(names), figsize=(4.4 * len(names), 4.1), sharex=True, sharey=True)
    limit = bands[["mean_pd", "bad_rate"]].max().max() * 1.08
    for ax, name in zip(np.atleast_1d(axes), names):
        part = bands[bands["model"] == name]
        ax.plot([0, limit], [0, limit], color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
        ax.plot(part["mean_pd"], part["bad_rate"], "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.set(title=name, xlabel="PD dự báo", xlim=(0, limit), ylim=(0, limit))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MultipleLocator(0.05))
            axis.set_major_formatter(_pct())
    np.atleast_1d(axes)[0].set_ylabel("Tỷ lệ xấu thực tế")
    fig.suptitle("Mỗi điểm là 10% khách hàng; nằm trên đường chéo là dự báo đúng", x=0.07, y=1.0, ha="left", fontsize=10, color=MUTED)
    return fig


def cutoff(curves: pd.DataFrame, chosen: int, cost_of_funds: float) -> plt.Figure:
    df = curves[np.isclose(curves["cost_of_funds"], cost_of_funds)]
    at_cut = df.set_index("cutoff").loc[chosen]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), gridspec_kw={"wspace": 0.3})
    fig.suptitle(f"Từ chối dưới {chosen} điểm: bỏ {vn_pct(1 - at_cut['approval_rate'], 0)} hồ sơ, "
                 f"tránh được {vn_pct(at_cut['bad_avoided'], 0)} số khoản xấu", x=0.09, y=1.06, ha="left", fontsize=12, fontweight="bold")
    panels = [("approval_rate", "Tỷ lệ duyệt", _pct(), (8, 6)), ("bad_rate", "Tỷ lệ xấu của khách được duyệt", _pct(), (8, 6)),
              ("economic_profit", "Lợi nhuận sau chi phí vốn (triệu USD)", FuncFormatter(lambda v, _: vn(v / 1e6)), (6, 16))]
    for ax, (col, title, fmt, offset) in zip(axes, panels):
        ax.plot(df["cutoff"], df[col], color=BLUE)
        ax.axvline(chosen, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
        value = at_cut[col]
        ax.plot(chosen, value, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate({"approval_rate": vn_pct(value, 0), "bad_rate": vn_pct(value), "economic_profit": vn(value / 1e6, 2)}[col], (chosen, value), xytext=offset, textcoords="offset points", fontsize=10)
        ax.set_title(title, fontsize=10.5, fontweight="normal")
        ax.set_xlabel("Điểm tối thiểu để duyệt")
        ax.margins(y=0.12)
        ax.yaxis.set_major_formatter(fmt)
    return fig


def importance(table: pd.DataFrame, top=12) -> plt.Figure:
    df = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(df) + 1.2))
    ax.barh(df["label"], df["mean_abs_shap"], color=BLUE, height=0.62)
    ax.grid(axis="x")
    ax.grid(visible=False, axis="y")
    ax.tick_params(axis="y", labelcolor=INK)
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 2)))
    ax.set(title="Biến ảnh hưởng mạnh nhất tới dự báo của LightGBM", xlabel="Mức ảnh hưởng trung bình |SHAP| (log-odds)")
    return fig


def segments(profile: pd.DataFrame) -> plt.Figure:
    df = profile.sort_values("bad_rate", ascending=False)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.2), sharey=True, gridspec_kw={"wspace": 0.12})
    ratio = df["bad_rate"].iloc[0] / df["bad_rate"].iloc[-1]
    fig.suptitle(f"Nhóm rủi ro nhất có tỷ lệ xấu gấp {vn(ratio)} lần nhóm an toàn nhất", x=0.125, y=1.06, ha="left",
                 fontsize=12, fontweight="bold")
    for ax, col, title in [(left, "share", "Tỷ trọng số khoản vay"), (right, "bad_rate", "Tỷ lệ xấu 12 tháng")]:
        ax.barh(df["segment"], df[col], color=BLUE, height=0.55)
        for name, value in zip(df["segment"], df[col]):
            ax.annotate(vn_pct(value), (value, name), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="normal")
        ax.grid(visible=False)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.margins(x=0.15)
    left.tick_params(axis="y", labelcolor=INK)
    return fig


def psi_by_quarter(health: pd.DataFrame, warning: float, alert: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    for version, color, label in [("v1", ORANGE, "v1 (có biến hỏng)"), ("v2", BLUE, "v2 (đã thay biến)")]:
        part = health[health["version"] == version]
        ax.plot(part["quarter"], part["score_psi"], color=color, marker="o", markersize=6, label=label)
    _threshold(ax, alert, f"Báo động {vn(alert, 2)}", x=0.3)
    _threshold(ax, warning, f"Cảnh báo {vn(warning, 2)}", x=0.3)
    ax.set(title="Thay biến hỏng giúp điểm số ra khỏi vùng báo động", ylabel="PSI so với tập phát triển", ylim=(0, 0.4))
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 1)))
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.98))
    return fig


def field_outage(monthly: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for col, color, label in [("score_change_filled_pct", ORANGE, "Thay đổi điểm so với lần vay trước"),
                              ("outstanding_filled_pct", BLUE, "Dư nợ gốc của khoản vay cũ")]:
        ax.plot(monthly["month"], monthly[col] / 100, color=color, marker="o", markersize=5, label=label)
    ax.set(title="Nguồn dữ liệu đứt từ tháng 9/2013, không phải khách hàng thay đổi",
           ylabel="Tỷ lệ khách cũ có dữ liệu", ylim=(0, 1.08))
    ax.tick_params(axis="x", rotation=45)
    ax.yaxis.set_major_formatter(_pct())
    ax.legend(loc="center left")
    return fig


def drift_heatmap(drift: pd.DataFrame, version: str) -> plt.Figure:
    table = drift[drift["version"] == version].pivot(index="label", columns="quarter", values="psi")
    table = table.loc[table.max(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(table) + 1.1))
    ax.imshow(table.clip(upper=0.5), cmap=HEAT, vmin=0, vmax=0.5, aspect="auto")
    for i, j in np.ndindex(table.shape):
        value = table.iat[i, j]
        ax.text(j, i, vn(value, 2), ha="center", va="center", fontsize=9, color="white" if value > 0.28 else INK)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(len(table)), table.index)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(f"PSI từng biến của scorecard {version} (từ 0,25 là trôi mạnh)")
    return fig
