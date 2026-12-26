import numpy as np
import pandas as pd
import pytest

from credit_risk.business import assign_grade, bad_rate_at_approval, cutoff_table, economic_profit
from credit_risk.monitoring import find_alerts, psi_level, score_psi


def test_grade_boundaries():
    assert assign_grade([660, 659, 630, 600, 599, 570, 569]).tolist() == ["A", "B", "B", "C", "D", "D", "E"]


def test_economic_profit_by_hand():
    # Vay 1.000, trả đủ gốc sau 1 năm, lãi 100. Dư nợ bình quân 500, chi phí vốn 10% là 50.
    loan = pd.DataFrame({"origination_date": ["2012-01-01"], "closed_date": ["2012-12-31"], "loan_amount": [1000.0],
                         "principal_paid": [1000.0], "profit_to_date": [100.0]})
    assert economic_profit(loan, 0.10).iloc[0] == pytest.approx(50, abs=0.1)
    assert economic_profit(loan, 0.0).iloc[0] == 100


def test_cutoff_table_and_same_approval_comparison():
    data = pd.DataFrame({"is_bad": [1, 0, 1, 0], "loan_amount": 100.0, "principal_paid": 100.0, "profit_to_date": [-50.0, 10, -50, 10],
                         "origination_date": "2012-01-01", "closed_date": "2013-01-01"})
    score = pd.Series([500, 550, 600, 650])
    table = cutoff_table(data, score, [500, 550, 650], 0.0).set_index("cutoff")
    assert table.loc[550, ["approval_rate", "bad_rate", "bad_avoided", "economic_profit"]].tolist() == pytest.approx([0.75, 1 / 3, 0.5, -30])
    assert table.loc[650, "bad_rate"] == 0
    result = bad_rate_at_approval(data["is_bad"], {"tốt": pd.Series([0.9, 0.1, 0.8, 0.2]), "tệ": pd.Series([0.1, 0.9, 0.2, 0.8])}, [0.5])
    assert result["bad_rate"].tolist() == [0, 1]


def test_score_psi_reacts_to_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(600, 40, 20_000))
    assert score_psi(ref, pd.Series(rng.normal(600, 40, 20_000))) < 0.01
    assert psi_level(score_psi(ref, pd.Series(rng.normal(585, 40, 20_000)))) == "Cảnh báo"
    assert psi_level(score_psi(ref, pd.Series(rng.normal(560, 40, 20_000)))) == "Báo động"


def test_alerts():
    health = pd.DataFrame({"quarter": ["Q1", "Q2"], "score_psi": [0.02, 0.30], "gini": [0.42, np.nan],
                           "base_gini": 0.43, "actual_vs_predicted": [0.70, np.nan]})
    drift = pd.DataFrame({"quarter": ["Q1", "Q2"], "label": ["Thu nhập", "Thu nhập"], "psi": [0.01, 0.40]})
    alerts = find_alerts(health, drift)
    assert alerts["metric"].tolist() == ["Thực tế/dự báo", "PSI biến: Thu nhập", "PSI điểm số"]
