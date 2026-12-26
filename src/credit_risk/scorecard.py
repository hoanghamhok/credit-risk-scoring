"""Scorecard: chọn biến, hồi quy logistic trên WoE và quy đổi ra điểm."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .config import CONFIG
from .features import FEATURES, LABELS, MISSING_MEANING, POLICY_DRIVEN
from .formatting import vn
from .woe import MISSING, WoEBinner


def select_features(X: pd.DataFrame, y, binner: WoEBinner) -> tuple[list[str], pd.DataFrame]:
    """Lọc biến qua từng cửa và ghi lại lý do. Chỉ được gọi trên tập train."""
    rule = CONFIG["selection"]
    iv, woe = binner.iv(), binner.transform(X)
    reason = {}

    for col in iv.index:
        expected = FEATURES[col][1]
        if col in POLICY_DRIVEN:
            reason[col] = "Loại: biến chính sách của nền tảng"
        elif iv[col] < rule["iv_min"]:
            reason[col] = f"Loại: IV dưới {vn(rule['iv_min'], 2)}"
        elif expected is not None and binner.trend(col) != expected:
            reason[col] = "Loại: ngược chiều nghiệp vụ"

    # Hai biến gần trùng thông tin: giữ biến có IV cao hơn
    kept = []
    for col in iv.index:
        if col in reason:
            continue
        twin = next((k for k in kept if abs(woe[col].corr(woe[k])) > rule["corr_max"]), None)
        if twin:
            reason[col] = f"Loại: trùng thông tin với '{LABELS[twin]}'"
        else:
            kept.append(col)

    # Loại lùi: bỏ dần biến sai dấu hoặc không có ý nghĩa thống kê
    while True:
        fit = sm.Logit(np.asarray(y), sm.add_constant(woe[kept])).fit(disp=0)
        coef, pvalue = fit.params.drop("const"), fit.pvalues.drop("const")
        # WoE cao = an toàn, nên hệ số đúng phải âm
        wrong_sign = coef[coef >= 0]
        if len(wrong_sign):
            worst, why = wrong_sign.idxmax(), "Loại: hệ số hồi quy sai dấu"
        elif pvalue.max() > rule["pvalue_max"]:
            worst, why = pvalue.idxmax(), f"Loại: p-value trên {vn(rule['pvalue_max'], 2)}"
        else:
            break
        kept.remove(worst)
        reason[worst] = why

    log = pd.DataFrame({"feature": iv.index, "label": [LABELS[c] for c in iv.index], "iv": iv.values})
    log["decision"] = [reason.get(c, "Giữ lại") for c in iv.index]
    return kept, log


class Scorecard:
    """điểm = offset + factor * ln(odds tốt:xấu), cộng dồn từ điểm của từng nhóm giá trị."""

    def __init__(self, binner: WoEBinner, features: list[str]):
        self.binner, self.features = binner, features
        scale = CONFIG["scorecard"]
        self.factor = scale["pdo"] / np.log(2)
        self.offset = scale["base_score"] - self.factor * np.log(scale["base_odds"])

    def fit(self, X: pd.DataFrame, y) -> "Scorecard":
        woe = self.binner.transform(X)[self.features]
        design = sm.add_constant(woe)
        fit = sm.Logit(np.asarray(y), design).fit(disp=0)
        self.intercept, self.coef = fit.params["const"], fit.params.drop("const")
        ci = fit.conf_int()
        self.summary = pd.DataFrame({
            "feature": self.features, "label": [LABELS[c] for c in self.features],
            "coef": self.coef.values, "ci_low": ci.loc[self.features, 0].values, "ci_high": ci.loc[self.features, 1].values,
            "p_value": fit.pvalues[self.features].values,
            "vif": [variance_inflation_factor(design.to_numpy(), i + 1) for i in range(len(self.features))]})

        base = (self.offset - self.factor * self.intercept) / len(self.features)
        rows = []
        for col in self.features:
            table = self.binner.tables_[col]
            rows.append(pd.DataFrame({
                "feature": col, "label": LABELS[col], "bin": table["bin"], "share": table["share"],
                "bad_rate": table["bad_rate"], "woe": table["woe"],
                "points": (base - self.factor * self.coef[col] * table["woe"]).round().astype(int)}))
        self.points = pd.concat(rows, ignore_index=True)
        self.neutral_points = round(base)  # điểm của một nhóm có rủi ro ngang mức chung
        return self

    def points_by_feature(self, X: pd.DataFrame) -> pd.DataFrame:
        """Điểm từng biến của từng khách; nhóm chưa từng gặp nhận điểm trung tính."""
        bins = self.binner.assign(X)
        lookup = {col: dict(zip(t["bin"], t["points"])) for col, t in self.points.groupby("feature")}
        return pd.DataFrame({col: bins[col].map(lookup[col]).astype(float).fillna(self.neutral_points)
                             for col in self.features}, index=X.index).astype(int)

    def score(self, X: pd.DataFrame) -> pd.Series:
        return self.points_by_feature(X).sum(axis=1).rename("score")

    def predict_pd(self, X: pd.DataFrame) -> pd.Series:
        """PD suy ngược từ điểm, nên hai khách cùng điểm luôn có cùng PD."""
        return self.score_to_pd(self.score(X)).rename("pd")

    def score_to_pd(self, score):
        return 1 / (1 + np.exp((score - self.offset) / self.factor))

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """Vì sao khách đầu tiên trong X có số điểm này: cộng/trừ bao nhiêu so với mức trung tính."""
        bins, points = self.binner.assign(X).iloc[0], self.points_by_feature(X).iloc[0]
        table = pd.DataFrame({"feature": self.features, "label": [LABELS[c] for c in self.features],
                              "bin": [MISSING_MEANING.get(c, MISSING) if bins[c] == MISSING else bins[c] for c in self.features],
                              "points": points.values})
        table["effect"] = table["points"] - self.neutral_points
        return table.sort_values("effect").reset_index(drop=True)
