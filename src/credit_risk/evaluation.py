"""Các thước đo và kiểm định dùng để đánh giá mô hình rủi ro.

Quy ước: y = 1 là khách xấu, p là xác suất vỡ nợ (PD) hoặc điểm rủi ro, càng cao càng xấu.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def ks_statistic(y, p) -> float:
    """Khoảng cách lớn nhất giữa hai đường phân phối luỹ kế của khách xấu và khách tốt."""
    fpr, tpr, _ = roc_curve(y, p)
    return float((tpr - fpr).max())


def performance(y, p) -> dict[str, float]:
    auc = roc_auc_score(y, p)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks_statistic(y, p),
            "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "bad_rate": float(np.mean(y)), "mean_pd": float(np.mean(p))}


def bootstrap_auc_ci(y, p, n_rounds=500, seed=42) -> tuple[float, float]:
    """Khoảng tin cậy 95% của AUC bằng lấy mẫu lại có hoàn lại."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_rounds):
        idx = rng.integers(0, len(y), len(y))
        aucs.append(_fast_auc(y[idx], p[idx]))
    return tuple(np.quantile(aucs, [0.025, 0.975]))


def _fast_auc(y, p) -> float:
    ranks = stats.rankdata(p)
    n_bad = y.sum()
    return (ranks[y == 1].sum() - n_bad * (n_bad + 1) / 2) / (n_bad * (len(y) - n_bad))


def delong_test(y, p1, p2) -> tuple[float, float]:
    """Kiểm định DeLong: hai mô hình trên CÙNG tập khách có AUC khác nhau thật không.
    Trả về (chênh lệch AUC, p-value)."""
    y = np.asarray(y)
    bad, good = y == 1, y == 0
    v_bad, v_good, aucs = [], [], []
    for p in (np.asarray(p1, float), np.asarray(p2, float)):
        # tỷ lệ khách tốt bị xếp dưới mỗi khách xấu, và ngược lại
        rank_all = stats.rankdata(p)
        from_bad = (rank_all[bad] - stats.rankdata(p[bad])) / good.sum()
        from_good = 1 - (rank_all[good] - stats.rankdata(p[good])) / bad.sum()
        v_bad.append(from_bad)
        v_good.append(from_good)
        aucs.append(from_bad.mean())
    cov = np.cov(v_bad) / bad.sum() + np.cov(v_good) / good.sum()
    diff = aucs[0] - aucs[1]
    variance = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if variance <= 0:
        return diff, 1.0
    return diff, float(2 * stats.norm.sf(abs(diff) / np.sqrt(variance)))


def risk_bands(y, p, n_bands=10) -> pd.DataFrame:
    """Chia khách thành các nhóm bằng nhau theo rủi ro giảm dần: bảng gains/lift và so PD với thực tế."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["band"] = pd.qcut(-df["p"].rank(method="first"), n_bands, labels=range(1, n_bands + 1)).astype(int)
    table = df.groupby("band").agg(n=("y", "size"), bad=("y", "sum"), mean_pd=("p", "mean")).reset_index()
    table["bad_rate"] = table["bad"] / table["n"]
    table["lift"] = table["bad_rate"] / df["y"].mean()
    table["cum_bad_captured"] = table["bad"].cumsum() / table["bad"].sum()
    return table


def hosmer_lemeshow(y, p, n_bands=10) -> tuple[float, float]:
    """Kiểm định PD dự báo có khớp tỷ lệ xấu thực tế không. p-value nhỏ nghĩa là lệch.
    Dùng n_bands bậc tự do vì áp dụng cho dữ liệu mới, không phải dữ liệu huấn luyện."""
    t = risk_bands(y, p, n_bands)
    expected = t["n"] * t["mean_pd"]
    chi2 = (((t["bad"] - expected) ** 2) / (expected * (1 - t["mean_pd"]))).sum()
    return float(chi2), float(stats.chi2.sf(chi2, n_bands))


def psi(expected_share, actual_share) -> float:
    """Population Stability Index giữa hai phân phối đã chia nhóm (cùng thứ tự nhóm)."""
    e = np.clip(np.asarray(expected_share, float), 1e-4, None)
    a = np.clip(np.asarray(actual_share, float), 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())
