-- Kiểm tra chất lượng dữ liệu. Mỗi truy vấn trả về số dòng vi phạm (n_rows).

-- name: trung_lap_ho_so
-- Số dòng lặp ListingNumber trong file gốc (đã loại khi nạp).
SELECT COUNT(*) - COUNT(DISTINCT ListingNumber) AS n_rows FROM stg_prosper;

-- name: khoan_vay_khong_co_ho_so
SELECT COUNT(*) AS n_rows
FROM loans AS l LEFT JOIN applications AS a ON a.listing_id = l.listing_id
WHERE a.listing_id IS NULL;

-- name: ngay_dong_truoc_ngay_giai_ngan
SELECT COUNT(*) AS n_rows FROM loans WHERE closed_date < origination_date;

-- name: khoan_xau_thieu_ngay_dong
SELECT COUNT(*) AS n_rows FROM loans
WHERE status IN ('Chargedoff', 'Defaulted') AND closed_date IS NULL;

-- name: ma_ky_vo_no_sai
-- default_cycle ghi 0-1 (vỡ nợ ngay kỳ đầu) nhưng khoản vay đóng sau hơn 6 tháng.
SELECT COUNT(*) AS n_rows FROM loans
WHERE default_cycle <= 1 AND status IN ('Chargedoff', 'Defaulted')
  AND julianday(closed_date) - julianday(origination_date) > 183;

-- name: lay_tin_dung_sau_giai_ngan
-- Phải bằng 0, nếu không dữ liệu tín dụng đã "nhìn thấy tương lai" (rò rỉ).
SELECT COUNT(*) AS n_rows
FROM credit_bureau AS b JOIN loans AS l ON l.listing_id = b.listing_id
WHERE b.pulled_date > l.origination_date;

-- name: so_khoan_vay_cu_khong_khop
-- Đếm lại số khoản vay trước đó bằng window function rồi so với số ghi trong hồ sơ.
WITH counted AS (
    SELECT a.listing_id,
           ROW_NUMBER() OVER (PARTITION BY a.customer_id ORDER BY l.origination_date, a.listing_id) - 1 AS n_previous
    FROM applications AS a JOIN loans AS l ON l.listing_id = a.listing_id
)
SELECT COUNT(*) AS n_rows
FROM counted AS c JOIN prior_history AS h ON h.listing_id = c.listing_id
WHERE h.prior_loans <> c.n_previous;

-- name: thu_nhap_khong_hop_le
-- Thu nhập dưới 100 USD/tháng: bỏ trống hoặc gõ nhầm (ví dụ 0,0833 = 1 USD/năm).
SELECT COUNT(*) AS n_rows FROM modeling_dataset WHERE monthly_income < 100;

-- name: dti_cham_tran
-- DTI bị chặn trên ở 10,01 theo đặc tả của Prosper.
SELECT COUNT(*) AS n_rows FROM modeling_dataset WHERE dti > 10;

-- name: dti_thieu_do_khong_xac_minh_thu_nhap
SELECT COUNT(*) AS n_rows FROM modeling_dataset WHERE dti IS NULL AND income_verifiable = 0;

-- name: dti_thieu_vi_ly_do_khac
SELECT COUNT(*) AS n_rows FROM modeling_dataset WHERE dti IS NULL AND income_verifiable = 1;
