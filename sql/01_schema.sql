-- Tách file phẳng 81 cột thành mô hình quan hệ giống kho dữ liệu của một công ty cho vay.
-- customers 1-n applications 1-1 loans 1-1 loan_cashflows
--                applications 1-1 credit_bureau
--                applications 1-0..1 prior_history   (chỉ khách đã từng vay)

DROP TABLE IF EXISTS modeling_dataset;
DROP TABLE IF EXISTS loan_cashflows;
DROP TABLE IF EXISTS loans;
DROP TABLE IF EXISTS prior_history;
DROP TABLE IF EXISTS credit_bureau;
DROP TABLE IF EXISTS applications;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id        TEXT PRIMARY KEY,
    first_loan_date    TEXT NOT NULL,
    last_loan_date     TEXT NOT NULL,
    n_loans            INTEGER NOT NULL,
    total_borrowed     REAL NOT NULL
);

CREATE TABLE applications (
    listing_id         INTEGER PRIMARY KEY,
    customer_id        TEXT NOT NULL REFERENCES customers (customer_id),
    listing_date       TEXT NOT NULL,
    loan_amount        REAL NOT NULL,
    term               INTEGER NOT NULL,
    purpose_code       INTEGER NOT NULL,
    state              TEXT,
    occupation         TEXT,
    employment_status  TEXT,
    employment_months  REAL,
    is_homeowner       INTEGER NOT NULL,
    income_range       TEXT,
    income_verifiable  INTEGER NOT NULL,
    monthly_income     REAL,
    dti                REAL
);

CREATE TABLE credit_bureau (
    listing_id                   INTEGER PRIMARY KEY REFERENCES applications (listing_id),
    pulled_date                  TEXT,
    credit_score_low             REAL,
    credit_score_high            REAL,
    first_credit_line            TEXT,
    current_lines                REAL,
    open_lines                   REAL,
    total_lines_7y               REAL,
    open_revolving_accounts      REAL,
    revolving_monthly_payment    REAL,
    inquiries_6m                 REAL,
    total_inquiries              REAL,
    current_delinquencies        REAL,
    amount_delinquent            REAL,
    delinquencies_7y             REAL,
    public_records_10y           REAL,
    public_records_12m           REAL,
    revolving_balance            REAL,
    bankcard_utilization         REAL,
    available_bankcard_credit    REAL,
    total_trades                 REAL,
    trades_never_delinquent_pct  REAL,
    trades_opened_6m             REAL
);

CREATE TABLE prior_history (
    listing_id             INTEGER PRIMARY KEY REFERENCES applications (listing_id),
    prior_loans            INTEGER NOT NULL,
    payments_billed        REAL,
    payments_on_time       REAL,
    payments_late_lt1m     REAL,
    payments_late_1m_plus  REAL,
    principal_borrowed     REAL,
    principal_outstanding  REAL,
    score_change           REAL
);

CREATE TABLE loans (
    loan_id           TEXT PRIMARY KEY,
    listing_id        INTEGER NOT NULL UNIQUE REFERENCES applications (listing_id),
    origination_date  TEXT NOT NULL,
    borrower_rate     REAL NOT NULL,
    monthly_payment   REAL,
    status            TEXT NOT NULL,
    closed_date       TEXT,
    default_cycle     REAL,
    days_past_due     INTEGER,
    months_on_book    INTEGER,
    -- Kết quả thẩm định của chính nền tảng: chỉ dùng làm mốc so sánh, không đưa vào mô hình
    platform_rating   TEXT,
    platform_score    REAL,
    platform_est_loss REAL
);

CREATE TABLE loan_cashflows (
    loan_id               TEXT PRIMARY KEY REFERENCES loans (loan_id),
    customer_payments     REAL,
    principal_paid        REAL,
    interest_and_fees     REAL,
    service_fees          REAL,
    collection_fees       REAL,
    gross_principal_loss  REAL,
    net_principal_loss    REAL,
    recovery_non_principal REAL
);
