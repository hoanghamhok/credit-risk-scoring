-- Truy nguyên nhân khi giám sát báo biến prior_score_change bị trôi.

-- name: ty_le_co_du_lieu_theo_thang
-- Chỉ xét khách cũ (khách mới vốn không có trường này). Nếu tỷ lệ có dữ liệu sụp đột ngột
-- trong khi vẫn có khách cũ thì lỗi nằm ở nguồn dữ liệu, không phải ở khách hàng.
SELECT strftime('%Y-%m', origination_date) AS month,
       COUNT(*) AS n_loans,
       ROUND(100.0 * AVG(prior_loans > 0), 1) AS repeat_share_pct,
       ROUND(100.0 * SUM(prior_score_change IS NOT NULL) / SUM(prior_loans > 0), 1) AS score_change_filled_pct,
       ROUND(100.0 * SUM(prior_principal_outstanding IS NOT NULL) / SUM(prior_loans > 0), 1) AS outstanding_filled_pct
FROM modeling_dataset
WHERE origination_date >= '2013-01-01'
GROUP BY month
ORDER BY month;
