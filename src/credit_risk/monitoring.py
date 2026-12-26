"""Giám sát scorecard sau triển khai: dữ liệu đầu vào có trôi không, mô hình còn đúng không."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import CONFIG
from .evaluation import ks_statistic, psi
from .features import LABELS
from .scorecard import Scorecard

RULE = CONFIG["monitoring"]


def score_psi(score_ref: pd.Series, score_new: pd.Series) -> float:
    """PSI của điểm số trên 10 khoảng bằng nhau của tập tham chiếu."""
    edges = np.unique(np.quantile(score_ref, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    share = [pd.cut(s, edges).value_counts(sort=False, normalize=True) for s in (score_ref, score_new)]
    return psi(*share)


def early_bad(data: pd.DataFrame) -> pd.Series:
    """Tín hiệu sớm cho khoản vay chưa đủ 12 tháng: đang trễ trên 30 ngày hoặc đã vỡ nợ."""
    return ((data["days_past_due"] > 30) | data["status"].isin(["Chargedoff", "Defaulted"])).astype(int)


def monitor(card: Scorecard, data: pd.DataFrame, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bảng theo dõi từng quý kể từ tập OOT: (sức khoẻ mô hình, PSI từng biến)."""
    score, pd_hat = card.score(X), card.predict_pd(X)
    bins = card.binner.assign(X[card.features])
    train = data["split"] == "train"
    test = data["split"] == "test"
    base_gini = 2 * roc_auc_score(data.loc[test, "is_bad"], pd_hat[test]) - 1

    health, drift = [], []
    for quarter, part in data[data["split"].isin(["oot", "prod"])].groupby("quarter"):
        idx = part.index
        row = {"quarter": quarter, "n_loans": len(idx), "score_psi": score_psi(score[train], score[idx]),
               "mean_pd": pd_hat[idx].mean()}

        matured = part.index[part["split"] == "oot"]          # đã đủ 12 tháng để biết kết quả
        n_bad = data.loc[matured, "is_bad"].sum()
        if n_bad >= RULE["min_bad"]:
            y, p = data.loc[matured, "is_bad"], pd_hat[matured]
            row |= {"n_bad": n_bad, "bad_rate": y.mean(), "gini": 2 * roc_auc_score(y, p) - 1,
                    "ks": ks_statistic(y, p), "actual_vs_predicted": y.mean() / p.mean()}

        early = early_bad(part)
        if early.sum() >= 50:
            row |= {"early_bad_rate": early.mean(), "early_gini": 2 * roc_auc_score(early, pd_hat[idx]) - 1}
        health.append(row)

        for col in card.features:
            order = card.binner.tables_[col]["bin"]
            ref, new = (bins.loc[i, col].value_counts(normalize=True).reindex(order).fillna(0) for i in (train, idx))
            drift.append({"quarter": quarter, "feature": col, "label": LABELS[col], "psi": psi(ref, new)})

    health = pd.DataFrame(health)
    health["base_gini"] = base_gini
    return health, pd.DataFrame(drift)


def psi_level(value: float) -> str:
    return "Báo động" if value >= RULE["psi_alert"] else "Cảnh báo" if value >= RULE["psi_warning"] else "Ổn định"


def find_alerts(health: pd.DataFrame, drift: pd.DataFrame) -> pd.DataFrame:
    """Gom mọi chỉ số vượt ngưỡng thành danh sách việc cần làm."""
    alerts = []
    for row in health.itertuples():
        level = psi_level(row.score_psi)
        if level != "Ổn định":
            alerts.append((row.quarter, level, "PSI điểm số", row.score_psi, "Xem biến nào trôi mạnh nhất ở bảng PSI từng biến"))
        if row.gini < row.base_gini - RULE["gini_drop"]:
            alerts.append((row.quarter, "Cảnh báo", "Gini", row.gini, "So với mô hình thách thức, cân nhắc xây lại"))
        if abs(row.actual_vs_predicted - 1) > RULE["calibration_gap"]:
            alerts.append((row.quarter, "Cảnh báo", "Thực tế/dự báo", row.actual_vs_predicted, "Hiệu chỉnh lại PD"))
    for row in drift[drift["psi"] >= RULE["psi_alert"]].itertuples():
        alerts.append((row.quarter, "Báo động", f"PSI biến: {row.label}", row.psi, "Kiểm tra nguồn dữ liệu và tỷ lệ trống"))
    return pd.DataFrame(alerts, columns=["quarter", "level", "metric", "value", "action"]).sort_values(
        ["quarter", "level", "value"], ascending=[True, True, False], ignore_index=True)
