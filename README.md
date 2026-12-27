# Chấm điểm tín dụng từ A đến Z

Hệ thống chấm điểm tín dụng hoàn chỉnh trên dữ liệu thật của nền tảng cho vay Prosper (Mỹ): nạp kho dữ liệu SQL, xây scorecard WoE/IV, so với XGBoost và LightGBM, chọn mức cắt theo lợi nhuận, phân khúc khách hàng, chấm điểm qua API và giám sát mô hình sau triển khai.

File gốc có 113.066 khoản vay sau khi bỏ dòng lặp. Dự án dùng 84.113 khoản giải ngân từ 7/2009, khi Prosper mở lại với quy trình thẩm định mới.

## Kết quả chính

Chất lượng mô hình và quyết định cho vay đo trên tập OOT: 12.514 khoản vay giải ngân sau giai đoạn dùng để xây mô hình. PSI đo trên các khoản vay mới hơn nữa, tới quý 1/2014.

| Mô hình | AUC (khoảng tin cậy 95%) | Gini | KS |
|---|---|---|---|
| LightGBM (mô hình thách thức) | 0,727 (0,708–0,745) | 0,453 | 0,349 |
| **Scorecard v2, 12 biến (đang dùng)** | **0,711 (0,692–0,729)** | **0,422** | **0,319** |
| Mô hình của chính Prosper | 0,694 (0,676–0,712) | 0,389 | 0,283 |

- **Quyết định cho vay:** từ chối khách dưới 570 điểm thì bỏ 18% hồ sơ nhưng tránh được 43% số khoản xấu. Tỷ lệ xấu giảm từ 6,1% xuống 4,3%.
- **Giám sát:** phát hiện nguồn dữ liệu của một biến bị đứt từ 9/2013, làm PSI của điểm số vọt lên 0,35. Phiên bản v2 thay biến đó, đưa PSI về 0,20–0,22 mà AUC không giảm.
- **Vì sao không chọn LightGBM:** nó tốt hơn thật (kiểm định DeLong, p = 0,001) nhưng khoảng cách nhỏ. Nếu cùng duyệt 80% hồ sơ, tỷ lệ xấu là 4,11% so với 4,24% của scorecard. Đổi lại, scorecard giải thích được từng điểm cộng trừ.

![Mức cắt điểm](reports/figures/11_muc_cat.png)

![PSI theo quý](reports/figures/13_psi.png)

## Khớp với yêu cầu tuyển dụng

Dự án bám theo mô tả vị trí Data Scientist, chương trình IT Freshers 2027 của F88.

| Yêu cầu | Phần tương ứng |
|---|---|
| Khai thác, làm sạch, phân tích dữ liệu khách hàng và khoản vay | [sql/](sql/), [notebook 01](notebooks/01_kham_pha_du_lieu.ipynb) |
| Xây đặc trưng, mô hình chấm điểm tín dụng | [features.py](src/credit_risk/features.py), [scorecard.py](src/credit_risk/scorecard.py), [notebook 02](notebooks/02_scorecard.ipynb) |
| Dự báo rủi ro | [models.py](src/credit_risk/models.py), [notebook 03](notebooks/03_mo_hinh_hoc_may.ipynb) |
| Phân khúc khách hàng | [segmentation.py](src/credit_risk/segmentation.py), [notebook 04](notebooks/04_phan_khuc.ipynb) |
| Kiểm định, đánh giá mô hình | [evaluation.py](src/credit_risk/evaluation.py): AUC, Gini, KS, bootstrap, DeLong, Hosmer–Lemeshow |
| Theo dõi mô hình sau triển khai | [monitoring.py](src/credit_risk/monitoring.py), [notebook 05](notebooks/05_giam_sat.ipynb), [dashboard](app/dashboard.py) |
| Xác suất, thống kê, hồi quy | Mann–Whitney, chi-square, hồi quy logistic, VIF (notebook 01 và 02) |
| Python, SQL | pandas, NumPy, scikit-learn; SQL có CTE, hàm cửa sổ, truy vấn vintage |
| Điểm cộng: XGBoost/LightGBM | [models.py](src/credit_risk/models.py), dò tham số bằng kiểm định chéo theo khách hàng |
| Điểm cộng: scorecard, WoE, IV | [woe.py](src/credit_risk/woe.py), tự viết thuật toán chia nhóm đơn điệu |
| Điểm cộng: nghiên cứu về mô hình rủi ro | Cả dự án, trình bày qua 5 [notebook](notebooks/) |

## Chạy dự án

Cần Python 3.12. Trong PowerShell, tại thư mục dự án:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_pipeline.py
```

Lần đầu chương trình tự tải file dữ liệu 86 MB. Sau đó toàn bộ quy trình chạy khoảng 2 phút. Có thể chạy lại riêng một bước, ví dụ `run_pipeline.py scorecard figures`.

```powershell
.venv\Scripts\python -m pytest                              # 39 kiểm thử
.venv\Scripts\python -m streamlit run app/dashboard.py      # dashboard: http://localhost:8501
.venv\Scripts\python -m uvicorn app.api:app                 # API: http://127.0.0.1:8000/docs
```

![Trang chấm điểm trong dashboard](docs/images/dashboard_cham_diem.jpg)

![Trang giám sát trong dashboard](docs/images/dashboard_giam_sat.jpg)

## Cấu trúc

```
config.yaml          toàn bộ tham số và giả định
run_pipeline.py      chạy các bước từ dữ liệu thô tới báo cáo
sql/                 tạo bảng, nạp, kiểm tra chất lượng, phân tích danh mục, vintage
src/credit_risk/     mã nguồn chính
app/                 API (FastAPI) và dashboard (Streamlit)
notebooks/           5 notebook giải thích từng phần, đã chạy sẵn kết quả
tests/               kiểm thử tự động
models/              mô hình đã huấn luyện
reports/             bảng kết quả (CSV) và biểu đồ
docs/                ảnh dashboard
data/                dữ liệu, không đưa lên git
```

## Các quyết định quan trọng

1. **Khách xấu là khách bị xoá nợ hoặc vỡ nợ trong 12 tháng đầu.** Cửa sổ cố định giúp so sánh công bằng khoản vay cũ với khoản vay mới.
2. **Chia mẫu theo khách hàng và theo thời gian.** Một người vay nhiều lần không nằm ở cả train lẫn test; tập OOT nằm hoàn toàn sau tập phát triển.
3. **Không đưa thẳng số tiền vay và kỳ hạn vào mô hình.** Hơn một nửa số khoản hạng thấp nhất vay đúng 4.000 USD, tức là biến này chép lại quyết định của Prosper chứ không mô tả khách. Tỷ lệ khoản vay/thu nhập thì vẫn giữ, vì trong cả bảy hạng của Prosper, khách vay nhiều so với thu nhập đều xấu hơn (notebook 02, mục 2.7).
4. **Không cân bằng lại dữ liệu.** Thử tăng trọng số khách xấu và lấy bớt khách tốt đều không cải thiện AUC, nhưng đẩy PD trung bình lên trên 40% trong khi thực tế chỉ 6%.
5. **Mức cắt cân giữa lợi nhuận sau chi phí vốn và tỷ lệ duyệt.** Lợi nhuận cao nhất ở mức 590 điểm, nhưng nhóm 570–589 gần như hoà vốn (notebook 03, mục 3.6), nên mình giữ mức 570 để không từ chối thêm 15% hồ sơ. Nếu bỏ qua chi phí vốn thì gần như nên duyệt tất cả.

## Hạn chế

- **Khác bối cảnh F88.** Đây là khoản vay tín chấp ở Mỹ giai đoạn 2009–2014, khi vỡ nợ gần như mất trắng phần gốc còn lại. Vay có tài sản bảo đảm sẽ có mức tổn thất và định nghĩa nợ xấu khác. Phương pháp dùng lại được, các con số thì không.
- **Chỉ thấy khoản vay đã được duyệt.** Không có hồ sơ bị từ chối nên mô hình chưa chắc đúng với nhóm khách đó.
- **Scorecard hơn mô hình của Prosper 0,017 AUC nhưng chưa có ý nghĩa thống kê** (p = 0,066).
- **PD đang cao hơn thực tế khoảng 12%** trên tập OOT, cần hiệu chỉnh định kỳ.
- **Cửa sổ 12 tháng** mới bắt được khoảng một phần ba số khoản sẽ vỡ nợ trong 36 tháng. Kiểm tra thêm cho thấy điểm số vẫn xếp hạng tốt ở mốc 24 tháng (AUC 0,709).
- **Chi phí vốn 10%/năm là giả định**, lấy theo [lãi suất trái phiếu F88 phát hành ra công chúng năm 2026](https://nhadautu.vn/f88-lan-dau-tien-phat-hanh-trai-phieu-ra-cong-chung-voi-lai-suat-10-nam-d101077.html). Lợi nhuận tính tới ngày chốt dữ liệu, khi phần lớn khoản vay chưa đáo hạn.
- **Phân khúc không tách rời nhau** (silhouette 0,18), chỉ nên dùng để hiểu khách và thiết kế sản phẩm.
- **Phần triển khai là mô phỏng** trên dữ liệu lịch sử, chưa chạy với khách thật.

## Dữ liệu

Prosper Loan Data, [bản do Udacity lưu trữ](https://s3.amazonaws.com/udacity-hosted-downloads/ud651/prosperLoanData.csv), không kèm giấy phép sử dụng. [Đặc tả của Prosper](https://www.prosper.com/Downloads/Services/Documentation/ProsperDataExport_Specification.pdf) cấm công bố hồ sơ tín dụng ở mức từng khoản vay. Vì vậy `data/` không nằm trong git, còn notebook, dashboard và báo cáo chỉ chứa số liệu tổng hợp.
