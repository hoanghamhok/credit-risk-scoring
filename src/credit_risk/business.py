"""Từ điểm số tới quyết định: hạng rủi ro, mức cắt và lãi/lỗ."""
import numpy as np
import pandas as pd

from .config import CONFIG


def assign_grade(score) -> np.ndarray:
    grades = CONFIG["scorecard"]["grades"]
    return np.select([np.asarray(score) >= cut for cut in grades.values()], list(grades), "E")


def economic_profit(data: pd.DataFrame, cost_of_funds: float) -> pd.Series:
    """Lãi/lỗ tới ngày chốt dữ liệu, trừ chi phí vốn trên dư nợ bình quân.

    profit_to_date là dòng tiền thật: lãi và phí đã thu - phí dịch vụ - gốc mất trắng.
    Dư nợ bình quân xấp xỉ bằng trung bình dư nợ đầu kỳ và cuối kỳ.
    """
    end = pd.to_datetime(data["closed_date"]).fillna(pd.Timestamp(CONFIG["target"]["snapshot_date"]))
    years = ((end - pd.to_datetime(data["origination_date"])).dt.days / 365.25).clip(lower=0)
    average_balance = data["loan_amount"] - data["principal_paid"] / 2
    return data["profit_to_date"] - cost_of_funds * average_balance * years


def cutoff_table(data: pd.DataFrame, score: pd.Series, cutoffs, cost_of_funds: float) -> pd.DataFrame:
    """Nếu chỉ duyệt khách có điểm từ mức cắt trở lên thì danh mục trông thế nào."""
    profit = economic_profit(data, cost_of_funds)
    rows = []
    for cutoff in cutoffs:
        ok = score >= cutoff
        rows.append({"cutoff": cutoff, "approval_rate": ok.mean(), "bad_rate": data.loc[ok, "is_bad"].mean(),
                     "bad_avoided": 1 - data.loc[ok, "is_bad"].sum() / data["is_bad"].sum(),
                     "disbursed": data.loc[ok, "loan_amount"].sum(), "economic_profit": profit[ok].sum()})
    return pd.DataFrame(rows)


def bad_rate_at_approval(y: pd.Series, risks: dict[str, pd.Series], approval_rates) -> pd.DataFrame:
    """Cùng một tỷ lệ duyệt, mô hình nào để lọt ít khách xấu hơn."""
    rows = []
    for name, risk in risks.items():
        order = y[risk.sort_values(kind="stable").index].to_numpy()
        for rate in approval_rates:
            rows.append({"model": name, "approval_rate": rate, "bad_rate": order[: round(rate * len(order))].mean()})
    return pd.DataFrame(rows)
