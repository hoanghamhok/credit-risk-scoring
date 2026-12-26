import numpy as np
import pytest
import statsmodels.api as sm

from credit_risk.scorecard import Scorecard, select_features
from credit_risk.woe import WoEBinner


@pytest.fixture(scope="module")
def fitted(synthetic):
    X, y = synthetic
    binner = WoEBinner().fit(X, y)
    kept, log = select_features(X, y, binner)
    return Scorecard(binner, kept).fit(X, y), log.set_index("feature")["decision"], X, y


def test_score_scale(fitted):
    card = fitted[0]
    odds = lambda score: (1 - card.score_to_pd(score)) / card.score_to_pd(score)
    assert odds(600) == pytest.approx(15)                     # 600 điểm là 15 tốt : 1 xấu
    assert odds(640) / odds(600) == pytest.approx(2)          # thêm 40 điểm thì odds gấp đôi


def test_selection_keeps_true_drivers_and_explains_rejections(fitted):
    _, decision, *_ = fitted
    for col in ["credit_score", "monthly_income", "inquiries_6m", "customer_type"]:
        assert decision[col] == "Giữ lại", col
    assert "chính sách" in decision["loan_amount"]
    assert "IV" in decision["total_inquiries"]
    assert "ngược chiều" in decision["open_lines"]
    assert "trùng thông tin" in decision["available_bankcard_credit"]


def test_points_reproduce_logistic_regression(fitted):
    """Làm tròn điểm chỉ được làm lệch tối đa nửa điểm mỗi biến so với hồi quy gốc."""
    card, _, X, y = fitted
    woe = sm.add_constant(card.binner.transform(X)[card.features])
    log_odds_good = -(woe @ np.r_[card.intercept, card.coef])
    exact = card.offset + card.factor * log_odds_good
    assert np.abs(card.score(X) - exact).max() <= 0.5 * len(card.features)


def test_coefficients_are_negative_and_pd_is_calibrated(fitted):
    card, _, X, y = fitted
    assert (card.coef < 0).all()                              # WoE cao là an toàn nên hệ số phải âm
    assert card.predict_pd(X).mean() == pytest.approx(y.mean(), rel=0.03)


def test_explanation_adds_up(fitted):
    card, _, X, _ = fitted
    reason = card.explain(X.head(1))
    assert reason["points"].sum() == card.score(X.head(1)).iloc[0]
    assert (reason["effect"] == reason["points"] - card.neutral_points).all()
