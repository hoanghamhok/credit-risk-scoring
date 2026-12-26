"""Chấm điểm một khách hàng mới. API và dashboard cùng gọi hàm này."""
from functools import lru_cache

import joblib
import pandas as pd

from .business import assign_grade
from .config import CONFIG, MODEL_DIR
from .features import RAW_COLUMNS, build_features
from .scorecard import Scorecard

VERSION = CONFIG["scorecard"]["champion"]


@lru_cache
def load_champion() -> Scorecard:
    return joblib.load(MODEL_DIR / f"scorecard_{VERSION}.joblib")


def score_applicant(applicant: dict) -> dict:
    """Trả về điểm, PD, hạng, quyết định và mức cộng/trừ điểm của từng biến."""
    card = load_champion()
    raw = pd.DataFrame([applicant]).reindex(columns=RAW_COLUMNS)     # thông tin không có thì để trống
    raw = raw.astype({col: float for col in applicant})
    X = build_features(raw)
    score = int(card.score(X).iloc[0])
    grade = str(assign_grade([score])[0])
    return {"score": score, "pd": float(card.score_to_pd(score)), "grade": grade,
            "decision": CONFIG["business"]["policy"][grade],
            "factors": card.explain(X).to_dict("records"), "model_version": VERSION}
