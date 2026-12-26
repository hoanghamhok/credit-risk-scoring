import numpy as np
import pandas as pd
import pytest

from credit_risk.woe import MISSING, WoEBinner


def test_woe_and_iv_match_hand_calculation():
    # nhóm "A": 80 tốt 20 xấu; nhóm "B": 95 tốt 5 xấu
    x = pd.DataFrame({"g": ["A"] * 100 + ["B"] * 100})
    y = [1] * 20 + [0] * 80 + [1] * 5 + [0] * 95
    table = WoEBinner().fit(x, y).tables_["g"].set_index("bin")
    good, bad = np.array([80.5, 95.5]) / 175.5, np.array([20.5, 5.5]) / 25.5      # có cộng 0,5
    assert table["woe"].to_list() == pytest.approx(np.log(good / bad))
    assert table["iv"].sum() == pytest.approx(((good - bad) * np.log(good / bad)).sum())
    assert table.loc["B", "woe"] > 0 > table.loc["A", "woe"]                       # an toàn hơn thì WoE dương


def test_numeric_bins_are_monotonic_and_large_enough(synthetic):
    X, y = synthetic
    binner = WoEBinner().fit(X, y)
    for col in ["credit_score", "monthly_income", "inquiries_6m", "open_lines"]:
        table = binner.tables_[col].query("bin != @MISSING")
        step = np.diff(table["bad_rate"])
        assert (step > 0).all() or (step < 0).all(), col
        assert table["share"].min() >= 0.05 * 0.97 and len(table) <= 6, col        # 3% hồ sơ là ô trống
    assert binner.trend("credit_score") == -1 and binner.trend("inquiries_6m") == 1


def test_irrelevant_variable_has_no_information_value(synthetic):
    X, y = synthetic
    iv = WoEBinner().fit(X, y).iv()
    assert iv["total_inquiries"] < 0.02 < iv["credit_score"]


def test_missing_and_unseen_values(synthetic):
    X, y = synthetic
    binner = WoEBinner().fit(X, y)
    assert MISSING in binner.tables_["monthly_income"]["bin"].to_list()
    new = X.head(3).assign(customer_type="Loại chưa từng gặp", credit_score=np.nan)
    assert (binner.transform(new)[["customer_type", "credit_score"]] == 0).all().all()      # không biết thì trung tính


def test_one_row_gets_same_woe_as_in_batch(synthetic):
    X, y = synthetic
    binner = WoEBinner().fit(X, y)
    batch = binner.transform(X.head(50))
    one_by_one = pd.concat([binner.transform(X.iloc[[i]]) for i in range(50)])
    pd.testing.assert_frame_equal(batch, one_by_one)


def test_bin_labels_describe_the_actual_edges():
    x = pd.DataFrame({"count": np.tile([0.0, 1, 2, 3, 4], 400), "ratio": np.tile([0.1, 0.2, 0.3, 0.4, 0.5], 400)})
    y = (np.random.default_rng(1).random(2000) < x["count"] * 0.15).astype(int)
    binner = WoEBinner().fit(x, y)
    assert binner.assign(x.head(1)).iloc[0].to_list() == ["0", "< 0,2"]
    assert binner.bin_names("count")[-1].startswith("≥ ")
