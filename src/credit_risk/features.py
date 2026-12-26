"""Làm sạch và tạo đặc trưng.

`build_features` được dùng chung cho lúc huấn luyện và lúc API chấm điểm khách mới,
nhờ vậy hai bên không bao giờ tính đặc trưng khác nhau (training-serving skew).
"""
import numpy as np
import pandas as pd

MIN_VALID_INCOME = 100  # USD/tháng; thấp hơn là bỏ trống hoặc gõ nhầm

PURPOSE_GROUPS = {1: "Trả nợ khác", 2: "Sửa nhà", 3: "Kinh doanh", 6: "Mua xe"}
EMPLOYMENT_GROUPS = {
    # "Employed" thay cho "Full-time"/"Part-time" từ cuối 2010: gộp lại để biến không trôi vì đổi định nghĩa
    "Employed": "Đi làm", "Full-time": "Đi làm", "Part-time": "Đi làm",
    "Self-employed": "Tự doanh", "Not employed": "Không đi làm",
    "Retired": "Khác", "Other": "Khác", "Not available": "Khác",
}

# Tên hiển thị và chiều rủi ro kỳ vọng theo nghiệp vụ:
#   +1: giá trị càng cao càng rủi ro | -1: càng cao càng an toàn | None: biến phân loại
FEATURES = {
    "credit_score": ("Điểm tín dụng bureau", -1),
    "monthly_income": ("Thu nhập tháng", -1),
    "dti": ("Tỷ lệ nợ/thu nhập (DTI)", +1),
    "dti_after_loan": ("DTI sau khi vay thêm", +1),
    "loan_to_income": ("Khoản vay/thu nhập năm", +1),
    "employment_months": ("Thâm niên công việc (tháng)", -1),
    "credit_age_months": ("Tuổi lịch sử tín dụng (tháng)", -1),
    "open_lines": ("Số dòng tín dụng đang mở", -1),
    "total_lines_7y": ("Tổng dòng tín dụng 7 năm", -1),
    "open_revolving_accounts": ("Số tài khoản quay vòng", -1),
    "inquiries_6m": ("Số lần hỏi vay 6 tháng", +1),
    "total_inquiries": ("Tổng số lần hỏi vay", +1),
    "trades_opened_6m": ("Số khoản mở mới 6 tháng", +1),
    "current_delinquencies": ("Số khoản đang trễ hạn", +1),
    "amount_delinquent": ("Số tiền đang trễ hạn", +1),
    "delinquencies_7y": ("Số lần trễ hạn 7 năm", +1),
    "trades_never_delinquent_pct": ("Tỷ lệ khoản chưa từng trễ", -1),
    "public_records_10y": ("Hồ sơ xấu công khai 10 năm", +1),
    "public_records_12m": ("Hồ sơ xấu công khai 12 tháng", +1),
    "revolving_balance": ("Dư nợ quay vòng", +1),
    "revolving_to_income": ("Dư nợ quay vòng/thu nhập năm", +1),
    "bankcard_utilization": ("Tỷ lệ sử dụng hạn mức thẻ", +1),
    "available_bankcard_credit": ("Hạn mức thẻ còn trống", -1),
    "loan_amount": ("Số tiền vay", +1),
    "term": ("Kỳ hạn vay (tháng)", +1),
    "prior_paid_ratio": ("Tỷ lệ gốc cũ đã trả", -1),
    "prior_score_change": ("Thay đổi điểm so với lần vay trước", -1),
    "customer_type": ("Loại khách hàng", None),
    "income_verifiable": ("Chứng minh được thu nhập", None),
    "is_homeowner": ("Sở hữu nhà", None),
    "employment_group": ("Tình trạng việc làm", None),
    "purpose_group": ("Mục đích vay", None),
}
NUMERIC = [name for name, (_, direction) in FEATURES.items() if direction is not None]
CATEGORICAL = [name for name, (_, direction) in FEATURES.items() if direction is None]
LABELS = {name: label for name, (label, _) in FEATURES.items()}

# Số tiền và kỳ hạn phản ánh hạn mức nền tảng cấp theo hạng rủi ro của chính họ (một nửa số khoản
# hạng thấp nhất đúng bằng 4.000 USD), không phản ánh bản chất khách hàng. Không đưa vào mô hình nào.
POLICY_DRIVEN = ["loan_amount", "term"]
MODEL_FEATURES = [name for name in FEATURES if name not in POLICY_DRIVEN]

# Ô trống ở các biến này có ý nghĩa nghiệp vụ, dùng khi giải thích điểm cho người đọc
MISSING_MEANING = {
    "monthly_income": "Không có thu nhập hợp lệ", "loan_to_income": "Không có thu nhập hợp lệ",
    "dti": "Không chứng minh được thu nhập", "prior_paid_ratio": "Khách mới",
}

# Các cột thô mà build_features cần, đều là thông tin có sẵn lúc nộp đơn
RAW_COLUMNS = [
    "listing_date", "loan_amount", "term", "purpose_code", "employment_status", "employment_months", "is_homeowner",
    "income_verifiable", "monthly_income", "dti", "credit_score", "first_credit_line", "open_lines", "total_lines_7y",
    "open_revolving_accounts", "inquiries_6m", "total_inquiries", "current_delinquencies", "amount_delinquent",
    "delinquencies_7y", "public_records_10y", "public_records_12m", "revolving_balance", "bankcard_utilization",
    "available_bankcard_credit", "trades_never_delinquent_pct", "trades_opened_6m", "prior_loans", "prior_late_lt1m",
    "prior_late_1m_plus", "prior_principal_borrowed", "prior_principal_outstanding", "prior_score_change",
]


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Nhận các cột thô (RAW_COLUMNS), trả về bảng đặc trưng cùng index."""
    df = raw[RAW_COLUMNS]
    out = pd.DataFrame(index=df.index)

    income = df["monthly_income"].where(df["monthly_income"] >= MIN_VALID_INCOME)
    annual_income = income * 12
    months_of_credit = (pd.to_datetime(df["listing_date"]) - pd.to_datetime(df["first_credit_line"])).dt.days / 30.4375

    # Khả năng trả nợ
    out["credit_score"] = df["credit_score"]
    out["monthly_income"] = income
    out["dti"] = df["dti"]
    out["dti_after_loan"] = df["dti"] + df["loan_amount"] / df["term"] / income
    out["loan_to_income"] = df["loan_amount"] / annual_income
    out["employment_months"] = df["employment_months"]
    out["loan_amount"] = df["loan_amount"]
    out["term"] = df["term"]

    # Bề dày và mức độ "khát" tín dụng
    out["credit_age_months"] = months_of_credit
    for col in ("open_lines", "total_lines_7y", "open_revolving_accounts",
                "inquiries_6m", "total_inquiries", "trades_opened_6m"):
        out[col] = df[col]

    # Lịch sử trễ hạn
    for col in ("current_delinquencies", "amount_delinquent", "delinquencies_7y",
                "trades_never_delinquent_pct", "public_records_10y", "public_records_12m"):
        out[col] = df[col]

    # Mức độ sử dụng hạn mức
    out["revolving_balance"] = df["revolving_balance"]
    out["revolving_to_income"] = df["revolving_balance"] / annual_income
    out["bankcard_utilization"] = df["bankcard_utilization"]
    out["available_bankcard_credit"] = df["available_bankcard_credit"]

    # Quan hệ cũ với công ty (trống nếu là khách mới)
    borrowed = df["prior_principal_borrowed"].where(df["prior_principal_borrowed"] > 0)
    out["prior_paid_ratio"] = (1 - df["prior_principal_outstanding"] / borrowed).clip(0, 1)
    out["prior_score_change"] = df["prior_score_change"]
    late = df["prior_late_lt1m"].fillna(0) + df["prior_late_1m_plus"].fillna(0)
    out["customer_type"] = np.select(
        [df["prior_loans"].fillna(0) == 0, late > 0], ["Khách mới", "Khách cũ từng trễ"], "Khách cũ đúng hạn")

    # Biến phân loại
    yes_no = {1: "Có", 0: "Không"}
    out["income_verifiable"] = df["income_verifiable"].map(yes_no)
    out["is_homeowner"] = df["is_homeowner"].map(yes_no)
    out["employment_group"] = df["employment_status"].map(EMPLOYMENT_GROUPS).fillna("Khác")
    out["purpose_group"] = df["purpose_code"].map(PURPOSE_GROUPS).fillna("Khác")

    out[NUMERIC] = out[NUMERIC].astype(float)
    out[CATEGORICAL] = out[CATEGORICAL].astype(object)
    return out[list(FEATURES)]
