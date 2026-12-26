"""Phân khúc khách hàng bằng K-Means."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .config import SEED

# Biến mô tả khách hàng. True: lấy log vì phân phối lệch mạnh.
SEGMENT_FEATURES = {
    "monthly_income": True, "credit_score": False, "credit_age_months": False, "open_lines": False,
    "bankcard_utilization": False, "delinquencies_7y": True, "prior_loans": True,
}


class CustomerSegmenter:
    """Chuẩn hoá -> K-Means -> đặt tên cụm theo đặc điểm nổi bật nhất của tâm cụm."""

    def __init__(self, n_segments: int):
        self.n_segments = n_segments

    def _prepare(self, X: pd.DataFrame, fit=False) -> np.ndarray:
        Z = X[list(SEGMENT_FEATURES)].astype(float)
        if fit:
            self.median_ = Z.median()
            self.low_, self.high_ = Z.quantile(0.01), Z.quantile(0.99)
        Z = Z.fillna(self.median_).clip(self.low_, self.high_, axis=1)
        for col, use_log in SEGMENT_FEATURES.items():
            if use_log:
                Z[col] = np.log1p(Z[col])
        if fit:
            self.mean_, self.std_ = Z.mean(), Z.std()
        return ((Z - self.mean_) / self.std_).to_numpy()

    def fit(self, X: pd.DataFrame) -> "CustomerSegmenter":
        self.kmeans_ = KMeans(self.n_segments, n_init=10, random_state=SEED).fit(self._prepare(X, fit=True))
        self.names_ = self._name_clusters()
        return self

    def _name_clusters(self) -> dict[int, str]:
        centers = pd.DataFrame(self.kmeans_.cluster_centers_, columns=list(SEGMENT_FEATURES))
        names = {}
        for col, name in [("prior_loans", "Khách quen quay lại"),
                          ("delinquencies_7y", "Từng trễ hạn nhiều lần"),
                          ("monthly_income", "Thu nhập cao, hồ sơ dày"),
                          ("credit_score", "Điểm cao, ít dùng thẻ")]:
            if len(names) < self.n_segments:
                names[int(centers[col].drop(index=list(names)).idxmax())] = name
        rest = [c for c in centers.index if c not in names]
        for i, cluster in enumerate(rest):
            names[cluster] = "Khách mới, dùng gần hết hạn mức" if len(rest) == 1 else f"Nhóm khác {i + 1}"
        return names

    def predict(self, X: pd.DataFrame) -> pd.Series:
        labels = self.kmeans_.predict(self._prepare(X))
        return pd.Series(labels, index=X.index, name="segment").map(self.names_)


def compare_k(X: pd.DataFrame, k_values=range(2, 9), sample=8000) -> pd.DataFrame:
    """Chọn số cụm: độ nén (inertia), độ tách (silhouette) và độ ổn định.

    Ổn định = phân cụm trên hai nửa dữ liệu ngẫu nhiên rồi xem hai cách chia có trùng nhau không
    (Adjusted Rand Index, 1 là trùng hoàn toàn).
    """
    rng = np.random.default_rng(SEED)
    Z = CustomerSegmenter(2)._prepare(X, fit=True)
    order = rng.permutation(len(Z))
    half_a, half_b, probe = order[: len(Z) // 2], order[len(Z) // 2:], order[:sample]
    rows = []
    for k in k_values:
        full = KMeans(k, n_init=5, random_state=SEED).fit(Z)
        a = KMeans(k, n_init=5, random_state=1).fit(Z[half_a]).predict(Z)
        b = KMeans(k, n_init=5, random_state=2).fit(Z[half_b]).predict(Z)
        rows.append({"k": k, "inertia": full.inertia_, "silhouette": silhouette_score(Z[probe], full.labels_[probe]),
                     "stability": adjusted_rand_score(a, b)})
    return pd.DataFrame(rows)
