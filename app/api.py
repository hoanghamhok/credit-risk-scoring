"""API chấm điểm tín dụng.

Chạy:       uvicorn app.api:app
Thử ngay:   http://127.0.0.1:8000/docs
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from credit_risk.scoring import VERSION, score_applicant

app = FastAPI(title="API chấm điểm tín dụng", version=VERSION)


class Applicant(BaseModel):
    monthly_income: float = Field(ge=0, description="Thu nhập tháng (USD)")
    dti: float | None = Field(None, ge=0, le=10.01, description="Nợ phải trả/thu nhập; bỏ trống nếu không chứng minh được thu nhập")
    credit_score: int = Field(ge=300, le=900, description="Điểm tín dụng bureau")
    loan_amount: float = Field(gt=0, description="Số tiền muốn vay (USD)")
    open_lines: int = Field(ge=0, description="Số dòng tín dụng đang mở")
    total_lines_7y: int = Field(ge=0, description="Tổng dòng tín dụng trong 7 năm")
    trades_opened_6m: int = Field(ge=0, description="Số khoản tín dụng mở mới trong 6 tháng")
    inquiries_6m: int = Field(ge=0, description="Số lần hỏi vay trong 6 tháng")
    total_inquiries: int = Field(ge=0, description="Tổng số lần hỏi vay")
    available_bankcard_credit: float = Field(ge=0, description="Hạn mức thẻ còn trống (USD)")
    amount_delinquent: float = Field(0, ge=0, description="Số tiền đang trễ hạn (USD)")
    prior_principal_borrowed: float = Field(0, ge=0, description="Tổng gốc đã vay trước đây; 0 nếu là khách mới")
    prior_principal_outstanding: float = Field(0, ge=0, description="Gốc còn nợ của các khoản cũ")

    model_config = {"json_schema_extra": {"example": {
        "monthly_income": 4500, "dti": 0.22, "credit_score": 700, "loan_amount": 6000, "open_lines": 8, "total_lines_7y": 24,
        "trades_opened_6m": 1, "inquiries_6m": 1, "total_inquiries": 4, "available_bankcard_credit": 3000}}}

    @model_validator(mode="after")
    def outstanding_within_borrowed(self):
        if self.prior_principal_outstanding > self.prior_principal_borrowed:
            raise ValueError("Gốc còn nợ không thể lớn hơn tổng gốc đã vay")
        return self


class Reason(BaseModel):
    label: str
    bin: str
    points_lost: int


class ScoreResult(BaseModel):
    score: int
    pd: float
    grade: str
    decision: str
    reasons: list[Reason]
    model_version: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": VERSION}


@app.post("/score")
def score(applicant: Applicant) -> ScoreResult:
    result = score_applicant(applicant.model_dump())
    # ba lý do kéo điểm xuống nhiều nhất, để giải thích cho khách và nhân viên thẩm định
    worst = [f for f in result["factors"] if f["effect"] < 0][:3]
    reasons = [Reason(label=f["label"], bin=f["bin"], points_lost=-f["effect"]) for f in worst]
    return ScoreResult(**{k: result[k] for k in ("score", "pd", "grade", "decision", "model_version")}, reasons=reasons)
