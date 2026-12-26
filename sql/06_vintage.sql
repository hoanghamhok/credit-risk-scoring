-- Phân tích vintage: tỷ lệ xấu luỹ kế theo số tháng kể từ ngày giải ngân (MOB).
-- Chỉ tính tới tháng mà MỌI khoản vay trong nhóm đã được quan sát đủ.

-- name: vintage_theo_nam
WITH RECURSIVE mob (m) AS (
    SELECT 1 UNION ALL SELECT m + 1 FROM mob WHERE m < 36
),
loan AS (   -- default_month: khoản vay vỡ nợ ở tháng thứ mấy sau giải ngân
    SELECT strftime('%Y', origination_date) AS vintage,
           origination_date,
           CASE WHEN status IN ('Chargedoff', 'Defaulted') THEN
                MAX(1, 12 * (strftime('%Y', closed_date) - strftime('%Y', origination_date))
                          + (strftime('%m', closed_date) - strftime('%m', origination_date))
                          + (strftime('%d', closed_date) > strftime('%d', origination_date)))
           END AS default_month
    FROM modeling_dataset
),
vintage_size AS (
    SELECT vintage, COUNT(*) AS n_loans, MAX(origination_date) AS last_origination
    FROM loan GROUP BY vintage
),
defaults AS (
    SELECT vintage, default_month, COUNT(*) AS n_default
    FROM loan WHERE default_month IS NOT NULL GROUP BY vintage, default_month
)
SELECT s.vintage,
       mob.m AS months_on_book,
       s.n_loans,
       ROUND(100.0 * SUM(COALESCE(d.n_default, 0)) OVER (PARTITION BY s.vintage ORDER BY mob.m)
             / s.n_loans, 3) AS cum_bad_rate_pct
FROM vintage_size AS s
CROSS JOIN mob
CROSS JOIN params AS p
LEFT JOIN defaults AS d ON d.vintage = s.vintage AND d.default_month = mob.m
WHERE date(s.last_origination, '+' || mob.m || ' months') <= p.snapshot_date
ORDER BY s.vintage, mob.m;
