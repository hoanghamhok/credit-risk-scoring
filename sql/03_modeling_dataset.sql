-- Bảng dữ liệu mô hình: thông tin CÓ SẴN LÚC NỘP ĐƠN + nhãn nợ xấu + tên tập mẫu.
-- Tham số (cửa sổ quan sát, ngày chốt...) đọc từ bảng params, vốn được nạp từ config.yaml.
--
-- Ngày vỡ nợ lấy từ closed_date, không lấy từ default_cycle: hàng trăm khoản có default_cycle = 1
-- nhưng khách đã trả nợ nhiều tháng, tức mã kỳ bị ghi sai (xem 04_quality_checks.sql).

CREATE TABLE modeling_dataset AS
SELECT
    a.listing_id, a.customer_id, l.loan_id, a.listing_date, l.origination_date,

    -- Đơn vay và nhân thân
    a.loan_amount, a.term, a.purpose_code, a.employment_status, a.employment_months,
    a.is_homeowner, a.income_verifiable, a.monthly_income, a.dti,

    -- Lịch sử tín dụng
    b.credit_score_low AS credit_score, b.first_credit_line, b.current_lines, b.open_lines,
    b.total_lines_7y, b.open_revolving_accounts, b.revolving_monthly_payment,
    b.inquiries_6m, b.total_inquiries, b.current_delinquencies, b.amount_delinquent,
    b.delinquencies_7y, b.public_records_10y, b.public_records_12m, b.revolving_balance,
    b.bankcard_utilization, b.available_bankcard_credit, b.total_trades,
    b.trades_never_delinquent_pct, b.trades_opened_6m,

    -- Lịch sử vay cũ tại công ty (NULL nếu là khách mới)
    COALESCE(h.prior_loans, 0) AS prior_loans,
    h.payments_billed       AS prior_payments_billed,
    h.payments_on_time      AS prior_payments_on_time,
    h.payments_late_lt1m    AS prior_late_lt1m,
    h.payments_late_1m_plus AS prior_late_1m_plus,
    h.principal_borrowed    AS prior_principal_borrowed,
    h.principal_outstanding AS prior_principal_outstanding,
    h.score_change          AS prior_score_change,

    -- Chỉ để so sánh và tính kết quả kinh doanh, KHÔNG phải đầu vào mô hình
    l.platform_rating, l.platform_score, l.platform_est_loss, l.borrower_rate,
    l.status, l.closed_date, l.days_past_due, l.months_on_book,
    c.interest_and_fees + c.service_fees + c.collection_fees + c.recovery_non_principal
        - c.net_principal_loss AS profit_to_date,
    c.principal_paid, c.gross_principal_loss, c.net_principal_loss,

    -- Nhãn: bị xoá nợ hoặc vỡ nợ trong cửa sổ quan sát
    CASE WHEN l.status IN ('Chargedoff', 'Defaulted')
          AND l.closed_date <= date(l.origination_date, '+' || p.performance_months || ' months')
         THEN 1 ELSE 0 END AS is_bad,

    -- DEV: phát triển mô hình | OOT: kiểm định ngoài thời gian | PROD: chưa đủ 12 tháng, chỉ để giám sát
    CASE WHEN date(l.origination_date, '+' || p.performance_months || ' months') > p.snapshot_date THEN 'PROD'
         WHEN l.origination_date >= p.oot_start THEN 'OOT'
         ELSE 'DEV' END AS sample
FROM applications AS a
JOIN credit_bureau        AS b ON b.listing_id = a.listing_id
JOIN loans                AS l ON l.listing_id = a.listing_id
JOIN loan_cashflows       AS c ON c.loan_id    = l.loan_id
LEFT JOIN prior_history   AS h ON h.listing_id = a.listing_id
CROSS JOIN params         AS p
WHERE l.origination_date >= p.observation_start;
