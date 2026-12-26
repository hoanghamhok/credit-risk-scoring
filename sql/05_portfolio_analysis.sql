-- Phân tích danh mục cho vay.

-- name: quy_mo_theo_quy
-- Doanh số, giá trị khoản vay, lãi suất và tỷ lệ xấu 12 tháng theo quý giải ngân.
SELECT strftime('%Y', origination_date) || 'Q' || ((CAST(strftime('%m', origination_date) AS INTEGER) + 2) / 3) AS quarter,
       COUNT(*)                                  AS n_loans,
       ROUND(SUM(loan_amount) / 1e6, 2)          AS disbursed_musd,
       ROUND(AVG(loan_amount), 0)                AS avg_loan,
       ROUND(100 * AVG(borrower_rate), 2)        AS avg_rate_pct,
       CASE WHEN SUM(sample = 'PROD') = 0
            THEN ROUND(100.0 * AVG(is_bad), 2) END AS bad_rate_pct
FROM modeling_dataset
GROUP BY quarter
ORDER BY quarter;

-- name: ty_le_xau_theo_hang_nen_tang
-- Hạng rủi ro do Prosper tự chấm, kèm tỷ trọng luỹ kế (window function).
SELECT platform_rating,
       COUNT(*) AS n_loans,
       ROUND(100.0 * AVG(is_bad), 2) AS bad_rate_pct,
       ROUND(100.0 * SUM(COUNT(*)) OVER (ORDER BY AVG(is_bad)) / SUM(COUNT(*)) OVER (), 1) AS cum_share_pct
FROM modeling_dataset
WHERE sample <> 'PROD' AND platform_rating IS NOT NULL
GROUP BY platform_rating
ORDER BY bad_rate_pct;

-- name: khach_moi_va_khach_quay_lai
SELECT CASE WHEN prior_loans = 0 THEN 'Khách mới'
            WHEN prior_late_1m_plus > 0 THEN 'Khách cũ, từng trễ từ 1 tháng'
            WHEN prior_late_lt1m > 0 THEN 'Khách cũ, từng trễ dưới 1 tháng'
            ELSE 'Khách cũ, luôn trả đúng hạn' END AS customer_type,
       COUNT(*) AS n_loans,
       SUM(is_bad) AS n_bad,
       ROUND(100.0 * AVG(is_bad), 2) AS bad_rate_pct
FROM modeling_dataset
WHERE sample <> 'PROD'
GROUP BY customer_type
ORDER BY bad_rate_pct;

-- name: ty_le_xau_theo_thu_nhap
-- Chia khách thành 5 nhóm thu nhập bằng NTILE.
WITH ranked AS (
    SELECT monthly_income, is_bad, NTILE(5) OVER (ORDER BY monthly_income) AS income_group
    FROM modeling_dataset
    WHERE sample <> 'PROD' AND monthly_income >= 100
)
SELECT income_group,
       ROUND(MIN(monthly_income), 0) AS income_from,
       ROUND(MAX(monthly_income), 0) AS income_to,
       COUNT(*) AS n_loans,
       ROUND(100.0 * AVG(is_bad), 2) AS bad_rate_pct
FROM ranked
GROUP BY income_group
ORDER BY income_group;

-- name: tuoi_no_tai_ngay_chot
-- Phân bổ nhóm nợ của các khoản còn dư nợ tại ngày chốt dữ liệu.
SELECT CASE WHEN days_past_due = 0 THEN '0. Đúng hạn'
            WHEN days_past_due <= 30 THEN '1. Trễ 1-30 ngày'
            WHEN days_past_due <= 60 THEN '2. Trễ 31-60 ngày'
            WHEN days_past_due <= 90 THEN '3. Trễ 61-90 ngày'
            ELSE '4. Trễ trên 90 ngày' END AS dpd_bucket,
       COUNT(*) AS n_loans,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct
FROM modeling_dataset
WHERE status NOT IN ('Chargedoff', 'Defaulted', 'Completed', 'Cancelled')
GROUP BY dpd_bucket
ORDER BY dpd_bucket;

-- name: ton_that_khi_vo_no
-- LGD thực tế: gốc mất sau thu hồi / gốc còn nợ lúc xoá nợ, theo năm giải ngân.
SELECT strftime('%Y', origination_date) AS vintage_year,
       COUNT(*) AS n_defaulted,
       ROUND(SUM(gross_principal_loss) / 1e6, 2) AS exposure_musd,
       ROUND(SUM(net_principal_loss) / 1e6, 2)   AS net_loss_musd,
       ROUND(100.0 * SUM(net_principal_loss) / SUM(gross_principal_loss), 1) AS lgd_pct
FROM modeling_dataset
WHERE gross_principal_loss > 0
GROUP BY vintage_year
ORDER BY vintage_year;
