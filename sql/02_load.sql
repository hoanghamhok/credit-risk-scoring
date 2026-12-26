-- Đổ dữ liệu từ bảng tạm stg_prosper sang các bảng quan hệ.

-- 871 dòng bị lặp ListingNumber, chỉ khác nhau ở ProsperScore.
-- Giữ dòng có điểm thấp nhất (thận trọng nhất) bằng ROW_NUMBER.
DROP TABLE IF EXISTS stg_dedup;
CREATE TABLE stg_dedup AS
SELECT *
FROM (
    SELECT s.*,
           ROW_NUMBER() OVER (PARTITION BY ListingNumber ORDER BY ProsperScore) AS rn
    FROM stg_prosper AS s
)
WHERE rn = 1;

INSERT INTO customers
SELECT MemberKey,
       MIN(substr(LoanOriginationDate, 1, 10)),
       MAX(substr(LoanOriginationDate, 1, 10)),
       COUNT(*),
       SUM(LoanOriginalAmount)
FROM stg_dedup
GROUP BY MemberKey;

INSERT INTO applications
SELECT ListingNumber, MemberKey, substr(ListingCreationDate, 1, 10),
       LoanOriginalAmount, Term, ListingCategory_num, BorrowerState, Occupation,
       EmploymentStatus, EmploymentStatusDuration, IsBorrowerHomeowner,
       IncomeRange, IncomeVerifiable, StatedMonthlyIncome, DebtToIncomeRatio
FROM stg_dedup;

INSERT INTO credit_bureau
SELECT ListingNumber, substr(DateCreditPulled, 1, 10),
       CreditScoreRangeLower, CreditScoreRangeUpper, substr(FirstRecordedCreditLine, 1, 10),
       CurrentCreditLines, OpenCreditLines, TotalCreditLinespast7years,
       OpenRevolvingAccounts, OpenRevolvingMonthlyPayment,
       InquiriesLast6Months, TotalInquiries,
       CurrentDelinquencies, AmountDelinquent, DelinquenciesLast7Years,
       PublicRecordsLast10Years, PublicRecordsLast12Months,
       RevolvingCreditBalance, BankcardUtilization, AvailableBankcardCredit,
       TotalTrades, TradesNeverDelinquent_pct, TradesOpenedLast6Months
FROM stg_dedup;

INSERT INTO prior_history
SELECT ListingNumber, TotalProsperLoans, TotalProsperPaymentsBilled, OnTimeProsperPayments,
       ProsperPaymentsLessThanOneMonthLate, ProsperPaymentsOneMonthPlusLate,
       ProsperPrincipalBorrowed, ProsperPrincipalOutstanding, ScorexChangeAtTimeOfListing
FROM stg_dedup
WHERE TotalProsperLoans > 0;

INSERT INTO loans
SELECT LoanKey, ListingNumber, substr(LoanOriginationDate, 1, 10), BorrowerRate, MonthlyLoanPayment,
       LoanStatus, substr(ClosedDate, 1, 10), LoanFirstDefaultedCycleNumber,
       LoanCurrentDaysDelinquent, LoanMonthsSinceOrigination,
       ProsperRating_alpha, ProsperScore, EstimatedLoss
FROM stg_dedup;

INSERT INTO loan_cashflows
SELECT LoanKey, LP_CustomerPayments, LP_CustomerPrincipalPayments, LP_InterestandFees,
       LP_ServiceFees, LP_CollectionFees, LP_GrossPrincipalLoss, LP_NetPrincipalLoss,
       LP_NonPrincipalRecoverypayments
FROM stg_dedup;

DROP TABLE stg_dedup;

CREATE INDEX idx_applications_customer ON applications (customer_id);
CREATE INDEX idx_loans_origination     ON loans (origination_date);
