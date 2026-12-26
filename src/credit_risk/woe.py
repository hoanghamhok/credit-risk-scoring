"""Chia nhóm và mã hoá Weight of Evidence (WoE), tính Information Value (IV).

    WoE(nhóm) = ln( %khách tốt trong nhóm / %khách xấu trong nhóm )
    IV(biến)  = tổng (%tốt - %xấu) * WoE

WoE > 0: nhóm an toàn hơn mức chung. IV đo sức phân biệt của cả biến:
dưới 0,02 là không dùng được; 0,02-0,1 yếu; 0,1-0,3 trung bình; trên 0,3 mạnh.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin

from .formatting import vn

MISSING = "Thiếu"
RARE = "Nhóm hiếm"


class WoEBinner(BaseEstimator, TransformerMixin):
    """Biến số: chia theo phân vị rồi gộp dần để tỷ lệ xấu đơn điệu, đủ mẫu và khác biệt có ý nghĩa.
    Biến phân loại: giữ nguyên từng mức, chỉ gộp các mức quá hiếm."""

    def __init__(self, max_prebins=20, min_bin_pct=0.05, max_bins=6, merge_pvalue=0.10):
        self.max_prebins = max_prebins
        self.min_bin_pct = min_bin_pct
        self.max_bins = max_bins
        self.merge_pvalue = merge_pvalue

    # ---------- học cách chia nhóm ----------
    def fit(self, X: pd.DataFrame, y) -> "WoEBinner":
        y = np.asarray(y).astype(int)
        self.features_ = list(X.columns)
        self.edges_, self.levels_, self.tables_, self.counts_ = {}, {}, {}, set()
        for col in self.features_:
            if pd.api.types.is_numeric_dtype(X[col]):
                values = X[col].to_numpy(float)
                self.edges_[col] = self._find_edges(values, y)
                known = values[~np.isnan(values)]
                if (known >= 0).all() and (known % 1 == 0).all() and max(self.edges_[col], default=0) < 100:
                    self.counts_.add(col)       # biến đếm: ghi nhãn "0", "1", "3 – 5" cho dễ hiểu
            else:
                share = X[col].value_counts(normalize=True)
                self.levels_[col] = sorted(share[share >= self.min_bin_pct].index)
            self.tables_[col] = self._make_table(col, self._assign(X[col]), y)
        return self

    def _find_edges(self, x: np.ndarray, y: np.ndarray) -> list[float]:
        """Trả về các điểm cắt bên trong; nhóm i gồm các giá trị trong [cắt i-1, cắt i)."""
        ok = ~np.isnan(x)
        x, y_ok = x[ok], y[ok]
        quantiles = np.quantile(x, np.linspace(0, 1, self.max_prebins + 1)[1:-1], method="higher")
        # làm tròn 2 chữ số có nghĩa để thẻ điểm dễ đọc (2.576 -> 2.600)
        cuts = [c for c in np.unique([float(f"{q:.2g}") for q in quantiles]) if x.min() < c <= x.max()]
        bins = np.digitize(x, cuts)
        n = np.bincount(bins, minlength=len(cuts) + 1).astype(float)
        bad = np.bincount(bins, weights=y_ok, minlength=len(cuts) + 1)
        sign = 1 if spearmanr(x, y_ok).statistic >= 0 else -1
        min_size = self.min_bin_pct * len(y)

        def merge(i):  # gộp nhóm i với nhóm i+1
            n[i] += n[i + 1]
            bad[i] += bad[i + 1]
            return np.delete(n, i + 1), np.delete(bad, i + 1), cuts[:i] + cuts[i + 1:]

        while len(n) > 1:
            rate = bad / n
            step = np.diff(rate) * sign
            pvalues = np.array([_same_risk_pvalue(n[i:i + 2], bad[i:i + 2]) for i in range(len(n) - 1)])
            if step.min() < 0:                                   # 1. sai chiều đơn điệu
                i = int(step.argmin())
            elif n.min() < min_size:                             # 2. nhóm quá ít mẫu
                small = int(n.argmin())
                left, right = small - 1, small
                i = right if left < 0 else left if right > len(n) - 2 else (left if pvalues[left] >= pvalues[right] else right)
            elif pvalues.max() > self.merge_pvalue or len(n) > self.max_bins:  # 3. hai nhóm kề không khác nhau
                i = int(pvalues.argmax())
            else:
                break
            n, bad, cuts = merge(i)
        return [float(c) for c in cuts]

    # ---------- gán nhóm và mã hoá ----------
    def _assign(self, s: pd.Series) -> pd.Series:
        col = s.name
        if col in self.edges_:
            values = s.to_numpy(float)
            names = np.array(self.bin_names(col), dtype=object)
            labels = names[np.digitize(values, self.edges_[col])]
            labels[np.isnan(values)] = MISSING
        else:
            labels = np.where(s.isna(), MISSING, np.where(s.isin(self.levels_[col]), s.astype(object), RARE))
        return pd.Series(labels, index=s.index, name=col, dtype=object)

    def bin_names(self, col: str) -> list[str]:
        """Nhóm "a – b" gồm a nhưng không gồm b, riêng biến đếm thì gồm cả hai đầu.
        Số viết kiểu Việt Nam: 2.500 và 0,18."""
        if not self.edges_[col]:
            return ["Tất cả"]
        if col in self.counts_:
            starts = [0] + [int(c) for c in self.edges_[col]]
            return [str(a) if b - a == 1 else f"{a} – {b - 1}" for a, b in zip(starts, starts[1:])] + [f"≥ {starts[-1]}"]
        cuts = [_format_number(c) for c in self.edges_[col]]
        return [f"< {cuts[0]}"] + [f"{a} – {b}" for a, b in zip(cuts, cuts[1:])] + [f"≥ {cuts[-1]}"]

    def _make_table(self, col: str, labels: pd.Series, y: np.ndarray) -> pd.DataFrame:
        table = pd.DataFrame({"bad": y, "n": 1}).groupby(labels.to_numpy()).sum()
        order = (self.bin_names(col) if col in self.edges_ else self.levels_[col] + [RARE]) + [MISSING]
        table = table.reindex([name for name in order if name in table.index])
        table["good"] = table["n"] - table["bad"]
        # cộng 0,5 để nhóm không có khách xấu vẫn tính được log
        dist_good = (table["good"] + 0.5) / (table["good"].sum() + 0.5)
        dist_bad = (table["bad"] + 0.5) / (table["bad"].sum() + 0.5)
        table["share"] = table["n"] / table["n"].sum()
        table["bad_rate"] = table["bad"] / table["n"]
        table["woe"] = np.log(dist_good / dist_bad)
        table["iv"] = (dist_good - dist_bad) * table["woe"]
        # quá ít mẫu để tin: coi như trung tính
        table.loc[table["share"] < 0.005, ["woe", "iv"]] = 0.0
        return table.rename_axis("bin").reset_index()[["bin", "n", "share", "good", "bad", "bad_rate", "woe", "iv"]]

    def assign(self, X: pd.DataFrame) -> pd.DataFrame:
        """Tên nhóm của từng khách ở từng biến."""
        return pd.DataFrame({col: self._assign(X[col]) for col in self.features_ if col in X}, index=X.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Đổi giá trị gốc thành WoE; nhóm chưa từng gặp nhận 0 (trung tính)."""
        labels = self.assign(X)
        return pd.DataFrame(
            {col: labels[col].map(dict(zip(self.tables_[col]["bin"], self.tables_[col]["woe"]))).astype(float).fillna(0.0)
             for col in labels}, index=X.index)

    def iv(self) -> pd.Series:
        return pd.Series({col: t["iv"].sum() for col, t in self.tables_.items()}).sort_values(ascending=False)

    def trend(self, col: str) -> int:
        """+1 nếu giá trị càng cao càng rủi ro, -1 nếu ngược lại, 0 nếu chỉ còn một nhóm."""
        rates = self.tables_[col].query("bin != @MISSING")["bad_rate"].to_numpy()
        return int(np.sign(rates[-1] - rates[0])) if len(rates) > 1 else 0


def _format_number(value: float) -> str:
    return vn(value, 0) if abs(value) >= 1000 else f"{value:.3g}".replace(".", ",")


def _same_risk_pvalue(n: np.ndarray, bad: np.ndarray) -> float:
    """p-value của kiểm định chi-square: hai nhóm có cùng tỷ lệ xấu hay không."""
    if bad.sum() == 0 or bad.sum() == n.sum():
        return 1.0
    return chi2_contingency(np.array([bad, n - bad]), correction=False).pvalue
