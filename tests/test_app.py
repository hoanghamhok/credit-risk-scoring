import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.api import Applicant, app
from credit_risk.features import RAW_COLUMNS
from credit_risk.pipeline import load_predictions
from credit_risk.scoring import score_applicant

client = TestClient(app)
EXAMPLE = Applicant.model_config["json_schema_extra"]["example"]


def post(**changes):
    return client.post("/score", json=EXAMPLE | changes)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_score_response():
    result = post().json()
    assert set(result) == {"score", "pd", "grade", "decision", "reasons", "model_version"}
    assert 0 < result["pd"] < 1 and result["grade"] in "ABCDE" and len(result["reasons"]) <= 3


def test_better_profile_gets_better_score():
    base = post().json()["score"]
    assert post(credit_score=820).json()["score"] > base > post(inquiries_6m=8).json()["score"]
    assert post(dti=None).json()["score"] < base                                 # không chứng minh được thu nhập


@pytest.mark.parametrize("bad_input", [{"credit_score": 1200}, {"loan_amount": 0}, {"monthly_income": "abc"},
                                       {"prior_principal_borrowed": 100, "prior_principal_outstanding": 200}])
def test_invalid_input_is_rejected(bad_input):
    assert post(**bad_input).status_code == 422


def test_live_scoring_equals_batch_scoring(real):
    """Chấm từng khách qua đường API phải ra đúng điểm mà pipeline đã chấm hàng loạt."""
    data, _ = real
    batch = load_predictions("scorecard")["score_v2"]
    numeric = [c for c in RAW_COLUMNS if c not in ("listing_date", "first_credit_line", "employment_status")]
    for i in data.sample(100, random_state=0).index:
        assert score_applicant(data.loc[i, numeric].to_dict())["score"] == batch[i]


def test_dashboard_opens_without_errors():
    page = AppTest.from_file("../app/dashboard.py", default_timeout=60).run()
    assert not page.exception and len(page.metric) == 4
