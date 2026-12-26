"""Kiểm tra trên dữ liệu thật: nhãn, cách chia mẫu và rò rỉ thông tin."""
import pandas as pd
import pytest

from credit_risk.config import CONFIG, RAW_CSV
from credit_risk.features import FEATURES, MODEL_FEATURES, RAW_COLUMNS, build_features
from credit_risk.pipeline import read_table


def test_customers_do_not_cross_train_and_test(real):
    data, _ = real
    customers = data.groupby("split")["customer_id"].agg(set)
    assert not customers["train"] & customers["test"]


def test_split_respects_time(real):
    data, _ = real
    dates = data.groupby("split")["origination_date"].agg(["min", "max"])
    assert max(dates.loc["train", "max"], dates.loc["test", "max"]) < dates.loc["oot", "min"]
    assert dates.loc["oot", "max"] < dates.loc["prod", "min"]


def test_label_matches_independent_calculation(real):
    """Tính lại nhãn bằng pandas từ file gốc, phải trùng từng khoản với nhãn tính bằng SQL."""
    data, _ = real
    raw = pd.read_csv(RAW_CSV, usecols=["ListingNumber", "LoanStatus", "ClosedDate", "LoanOriginationDate"]).drop_duplicates("ListingNumber")
    closed, opened = (pd.to_datetime(raw[c], format="ISO8601") for c in ("ClosedDate", "LoanOriginationDate"))
    bad = raw["LoanStatus"].isin(["Chargedoff", "Defaulted"]) & (closed.dt.normalize() <= opened.dt.normalize() + pd.DateOffset(months=12))
    label = pd.Series(bad.astype(int).to_numpy(), index=raw["ListingNumber"])
    assert (label.reindex(data["listing_id"]).to_numpy() == data["is_bad"].to_numpy()).all()


def test_no_information_from_after_the_application(real):
    outcome = {"status", "closed_date", "days_past_due", "months_on_book", "profit_to_date", "principal_paid", "gross_principal_loss",
               "net_principal_loss", "platform_rating", "platform_score", "platform_est_loss", "borrower_rate", "is_bad"}
    assert outcome.isdisjoint(RAW_COLUMNS) and outcome.isdisjoint(MODEL_FEATURES)
    quality = read_table("sql_kiem_tra_chat_luong").set_index("check")["n_rows"]
    assert quality["lay_tin_dung_sau_giai_ngan"] == 0


def test_vintage_curve_agrees_with_label(real):
    """Tỷ lệ xấu luỹ kế ở tháng 12 (tính bằng một truy vấn khác) phải bằng tỷ lệ của nhãn."""
    data, _ = real
    vintage = read_table("sql_vintage_theo_nam")
    at_12 = vintage[vintage["months_on_book"] == CONFIG["target"]["performance_months"]].set_index("vintage")["cum_bad_rate_pct"]
    for year in (2009, 2010, 2011, 2012):
        loans = data[data["origination_date"].str.startswith(str(year))]
        assert 100 * loans["is_bad"].mean() == pytest.approx(at_12[year], abs=0.001)


def test_features_are_clean_and_identical_for_a_single_row(real):
    data, X = real
    assert list(X.columns) == list(FEATURES)
    assert X["monthly_income"].min() >= 100 and X["prior_paid_ratio"].dropna().between(0, 1).all()
    assert X.loc[data["prior_loans"] == 0, "prior_paid_ratio"].isna().all()
    for i in (0, 12_345, 60_000):
        pd.testing.assert_frame_equal(build_features(data.loc[[i]]), X.loc[[i]])


def test_reported_scorecard_is_sound():
    coefficients = read_table("scorecard_v2_coefficients")
    assert (coefficients["coef"] < 0).all() and (coefficients["p_value"] < 0.05).all() and coefficients["vif"].max() < 2.5
