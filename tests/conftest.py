import numpy as np
import pandas as pd
import pytest

from credit_risk.config import DATASET
from credit_risk.dataset import load_dataset


@pytest.fixture(scope="session")
def synthetic():
    """20.000 hồ sơ giả lập với quy luật biết trước, để kiểm tra thuật toán có tìm lại đúng quy luật không."""
    rng = np.random.default_rng(0)
    n = 20_000
    X = pd.DataFrame({
        "credit_score": rng.normal(700, 50, n).round(-1),        # cao thì an toàn
        "monthly_income": rng.lognormal(8.4, 0.5, n),            # cao thì an toàn
        "inquiries_6m": rng.poisson(1.2, n).astype(float),       # nhiều thì rủi ro
        "total_inquiries": rng.poisson(4, n).astype(float),      # không liên quan tới rủi ro
        "open_lines": rng.poisson(8, n).astype(float),           # nhiều thì rủi ro: NGƯỢC với kỳ vọng nghiệp vụ
        "customer_type": rng.choice(["Khách mới", "Khách cũ đúng hạn", "Khách cũ từng trễ"], n, p=[0.7, 0.2, 0.1]),
    })
    X["available_bankcard_credit"] = X["monthly_income"] * rng.normal(2, 0.5, n).clip(0.1)      # đi theo thu nhập nhưng nhiễu hơn
    X["loan_amount"] = X["monthly_income"] * rng.normal(2, 1.0, n).clip(0.2)          # biến chính sách
    logit = (-2.6 - 0.012 * (X["credit_score"] - 700) - 0.6 * (np.log(X["monthly_income"]) - 8.4)
             + 0.30 * (X["inquiries_6m"] - 1.2) + 0.12 * (X["open_lines"] - 8) + 0.6 * (X["customer_type"] == "Khách cũ từng trễ"))
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    X.loc[rng.random(n) < 0.03, "monthly_income"] = np.nan
    return X, y


@pytest.fixture(scope="session")
def real():
    """Dữ liệu thật đã xử lý. Dữ liệu không nằm trong git nên máy chưa chạy pipeline sẽ bỏ qua các kiểm thử này."""
    if not DATASET.exists():
        pytest.skip("Cần chạy run_pipeline.py trước")
    return load_dataset()
