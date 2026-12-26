import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.evaluation import bootstrap_auc_ci, delong_test, hosmer_lemeshow, ks_statistic, performance, psi, risk_bands


def test_small_example_by_hand():
    y, p = [0, 0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4, 0.5]         # 6 cặp tốt-xấu, 5 cặp xếp đúng
    result = performance(y, p)
    assert result["auc"] == pytest.approx(5 / 6) and result["gini"] == pytest.approx(2 / 3)
    assert ks_statistic(y, p) == pytest.approx(2 / 3)


def test_bootstrap_interval_contains_auc():
    rng = np.random.default_rng(0)
    p = rng.random(5000)
    y = (rng.random(5000) < p * 0.3).astype(int)
    low, high = bootstrap_auc_ci(y, p, n_rounds=200)
    assert low < roc_auc_score(y, p) < high and high - low < 0.06


def test_delong_false_alarm_rate_is_five_percent():
    """Hai mô hình ngang sức: kiểm định ở mức 5% chỉ được báo khác nhau khoảng 5% số lần."""
    rng = np.random.default_rng(0)
    pvalues = []
    for _ in range(400):
        signal = rng.normal(size=600)
        y = (rng.random(600) < 1 / (1 + np.exp(1.5 - signal))).astype(int)
        pvalues.append(delong_test(y, signal + rng.normal(size=600), signal + rng.normal(size=600))[1])
    assert 0.02 < np.mean(np.array(pvalues) < 0.05) < 0.09


def test_delong_difference_and_detection():
    rng = np.random.default_rng(1)
    signal = rng.normal(size=5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(2 - signal))).astype(int)
    strong, weak = signal + rng.normal(0, 0.3, 5000), signal + rng.normal(0, 3, 5000)
    diff, pvalue = delong_test(y, strong, weak)
    assert diff == pytest.approx(roc_auc_score(y, strong) - roc_auc_score(y, weak)) and pvalue < 1e-6
    assert delong_test(y, strong, strong) == (0, 1.0)


def test_hosmer_lemeshow_accepts_good_pd_and_rejects_inflated_pd():
    rng = np.random.default_rng(0)
    rejected = 0
    for _ in range(200):
        p = rng.beta(2, 20, 3000)
        rejected += hosmer_lemeshow((rng.random(3000) < p).astype(int), p)[1] < 0.05
    assert rejected / 200 < 0.12
    p = rng.beta(2, 20, 20_000)
    y = (rng.random(20_000) < p).astype(int)
    assert hosmer_lemeshow(y, p * 1.4)[1] < 1e-6


def test_psi():
    assert psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == 0
    assert psi([0.5, 0.5], [0.6, 0.4]) == pytest.approx(0.1 * np.log(1.2) - 0.1 * np.log(0.8))
    assert np.isfinite(psi([0.5, 0.5], [1, 0]))               # nhóm trống không được làm hỏng phép tính


def test_risk_bands_are_ordered_and_complete():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    table = risk_bands(y, p)
    assert table["n"].tolist() == [100] * 10 and table["bad"].sum() == y.sum()
    assert table["mean_pd"].is_monotonic_decreasing and table["cum_bad_captured"].iloc[-1] == pytest.approx(1)
