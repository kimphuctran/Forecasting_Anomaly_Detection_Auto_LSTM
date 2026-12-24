# Dự báo và phát hiện bất thường bằng LSTM

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

Kho mã đi kèm [Nguyen, Tran, Thomassey và Hamad (2021)](https://doi.org/10.1016/j.ijinfomgt.2020.102282). Thí nghiệm phát hiện bất thường dùng năm chuỗi thời gian phụ thuộc lẫn nhau. Thí nghiệm dự báo trên NASA C-MAPSS FD001 tách các động cơ khi kiểm định. Dữ liệu bán lẻ riêng không thuộc đánh giá này.

[Bộ tự mã hóa LSTM và SVM một lớp](Anomaly_detection/LSTM_Autoencorder.ipynb) · [Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Anomaly_detection/LSTM_Autoencorder.ipynb)

[NASA FD001 · Tuổi thọ hữu ích còn lại](Time_Series_Prediction/Lstm.ipynb) · [Colab](https://colab.research.google.com/github/kimphuctran/Forecasting_Anomaly_Detection_Auto_LSTM/blob/master/Time_Series_Prediction/Lstm.ipynb)

## Bảng kết quả

Sau khi tải hoặc sao chép kho mã, mở [bảng kết quả](docs/results-dashboard.html) trong trình duyệt. Trang hoạt động ngoại tuyến. Chọn **Tiếng Việt** trong trình đơn ở đầu trang.

![Bảng kết quả](docs/images/interface.webp)

Hình đánh giá đã lưu trình bày mô phỏng bất thường trên năm kênh và kết quả về tuổi thọ hữu ích còn lại trên NASA FD001. Các nhiệm vụ và phạm vi kiểm định khác nhau nên không thể so sánh trực tiếp.

## Phát hiện bất thường đa biến

[Bộ tạo dữ liệu](bench/signals.py) sinh 10.000 quan sát mỗi hạt giống. Từ chỉ số 8000 đến 8499, nhu cầu, đơn hàng và giao hàng dao động. Tồn kho và độ trễ vẫn bình thường. Mỗi lần trong năm lần chạy (1234–1238) cho 2.991 quyết định. Bất thường là lớp dương. Bảng ghi trung bình và độ lệch chuẩn mẫu cho hai điểm F1.

| Phần dư của LSTM chung | Độ chính xác dự đoán dương | Độ nhạy | F1 phát hiện bất thường | Macro-F1 | Độ chính xác tổng thể |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVM một lớp | 0.9628 | 0.9884 | 0.9754 ± 0.0064 | 0.9852 ± 0.0039 | 0.9916 |
| MSE tái dựng | 0.9635 | 0.9112 | 0.9360 ± 0.0069 | 0.9618 ± 0.0040 | 0.9792 |

Độ trễ phát hiện trung bình là 3,8 mẫu với SVM và 8,8 mẫu với sai số tái dựng. Với hạt giống 1234, SVM phát hiện 492 trong 500 thời điểm bất thường và báo động giả 16 lần. Kết quả chỉ xét sự kiện mô phỏng.

[Tín hiệu](results/simulated_signals.csv.gz) · [14.955 quyết định](results/anomaly_predictions.csv) · [Ngưỡng và chỉ số](results/anomaly.json)

## Thử nghiệm ghép cặp

Với mỗi hạt giống, giữ nguyên SVM và ngưỡng cho sáu chuỗi mới dùng chung nhiễu. Năm can thiệp có cùng thời điểm bắt đầu ngẫu nhiên. Đối chứng bình thường có tỷ lệ dương tính giả 0,522%.

| Can thiệp | Độ chính xác dự đoán dương | Độ nhạy | F1 phát hiện bất thường |
| --- | ---: | ---: | ---: |
| Dao động ba kênh | 0.9522 | 0.9844 | 0.9680 |
| Dao động nửa biên độ | 0.9206 | 0.4004 | 0.5567 |
| Dịch mức tồn kho và độ trễ | 0.9511 | 0.9928 | 0.9715 |
| Chỉ thay đổi độ trễ | 0.9516 | 0.9944 | 0.9725 |
| Đảo chiều quan hệ giữa đơn hàng và giao hàng | 0.9550 | 0.7884 | 0.8623 |

[Kết quả theo kịch bản](results/simulation.json)

Huấn luyện lại từng bộ phát hiện với các hạt giống 2400–2404. Năm hàng đầu là F1 trung bình theo điểm thời gian, hàng cuối là tỷ lệ dương tính giả.

| Kịch bản | SVM một lớp | Mô hình mùa vụ | Kết hợp |
| --- | ---: | ---: | ---: |
| Dao động ba kênh | 0.9401 | 0.9739 | 0.9488 |
| Dao động nửa biên độ | 0.5392 | 0.5394 | 0.6325 |
| Dịch mức tồn kho và độ trễ | 0.9435 | 0.9750 | 0.9497 |
| Chỉ thay đổi độ trễ | 0.9451 | 0.9753 | 0.9495 |
| Đảo chiều quan hệ giữa đơn hàng và giao hàng | 0.8546 | 0.3296 | 0.8414 |
| Đối chứng bình thường, tỷ lệ dương tính giả | 1.785% | 0.548% | 1.511% |

[Chỉ số theo hạt giống](results/periodic.json) · [89.730 quyết định](results/periodic_predictions.csv.gz)

## Kết quả giải thích (XAI)

LSTM–SVM cộng đóng góp có dấu của phần dư theo kênh và thời điểm. Bộ phát hiện quan hệ cộng tính đánh giá riêng năm phép đo và mười quan hệ có trễ. Với hạt giống 3400–3404, Top-1 là tỷ lệ cảnh báo đúng xếp kênh bị thay đổi lên đầu. Chỉ số đồng thời chia cùng số trường hợp đó cho mọi thời điểm bất thường, kể cả khi bỏ sót. Điểm số giải thích quyết định của bộ phát hiện, chưa xác định quan hệ nhân quả.

| Sự kiện | LSTM–SVM F1 | Top-1 | Đồng thời | F1 theo quan hệ | Top-1 | Đồng thời |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dao động ba kênh | 95.75% | 90.16% | 88.84% | 92.44% | 100.00% | 99.00% |
| Dao động nửa biên độ | 50.84% | 83.42% | 30.64% | 91.40% | 100.00% | 95.56% |
| Dịch mức tồn kho và độ trễ | 95.62% | 60.51% | 59.60% | 92.85% | 100.00% | 99.72% |
| Chỉ thay đổi độ trễ | 96.12% | 74.10% | 73.76% | 92.74% | 100.00% | 99.44% |
| Phụ thuộc đảo chiều | 85.78% | 55.75% | 44.92% | 79.63% | 100.00% | 73.48% |

[Hướng dẫn XAI](XAI.md) · [Quyết định đơn lẻ](XAI.md#reproduce-the-audit) · [Phương trình](XAI.md#recorded-outputs) · [Audit](results/xai.json) · [Cảnh báo](results/xai_holdout.csv.gz) · [Ví dụ](results/xai_examples.json)

![XAI](results/xai.png)

## Tuổi thọ hữu ích còn lại trên FD001

Chia 100 động cơ huấn luyện thành năm phần, mỗi lượt dùng 80 động cơ để khớp mô hình và 20 để kiểm định. RMSE kiểm định trung bình xác định mô hình xu hướng trước khi mở tập kiểm thử. Đánh giá theo chu kỳ tại quan sát cuối của cả 100 động cơ kiểm thử, dùng nhãn thực không chặn trên. RMSE giảm 34,55% so với LSTM cơ bản nhưng vẫn cao hơn mức lịch sử 9,71. Hai quy trình khác nhau.

| Đặc trưng LSTM | RMSE kiểm định có giới hạn | RMSE kiểm thử, 100 động cơ | MAE kiểm thử, 100 động cơ | RMSE, 63 động cơ có ≥120 chu kỳ | RMSE, 37 động cơ có <120 chu kỳ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cơ bản | 15.170 | 17.287 | 12.776 | 16.940 | 17.861 |
| Bối cảnh | 7.538 | 11.625 | 8.185 | 7.334 | 16.543 |
| Xu hướng | 7.255 | 11.314 | 7.819 | 7.149 | 16.091 |

[Dự đoán](results/rul_predictions.csv) · [Kiểm định và chỉ số](results/rul.json)

![NASA C-MAPSS FD001](results/benchmark.png)

## Tái lập kết quả

Tại thư mục gốc, chạy Python 3.11 hoặc 3.12 trên CPU. Notebook và dòng lệnh dùng chung mô-đun. Trong notebook phát hiện bất thường, `RETRAIN = False` tải kết quả đã lưu. `RETRAIN = True` chạy lại thí nghiệm và `RETRAIN_XAI = True` tạo lại kiểm toán giải thích.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m bench.anomaly --output runs
python -m bench.simulation --output runs --export
python -m bench.periodic --output runs
python -m bench.xai --output runs
python -m bench.xai_plot --results runs
python -m bench.fd001 --data data
python -m bench.rul --data data --output runs
python -m bench.figures --results runs
```

Ghép 50.000 hàng xuất với các dự đoán theo `seed` và `index`. Tạo cửa sổ 10 × 5 sau khi chia theo thời gian, không vượt ranh giới khối. Mỗi cảnh báo được đánh giá tại cuối cửa sổ. Ngưỡng phân vị 99,5% không bảo đảm tỷ lệ cố định khi có trôi dữ liệu hoặc phụ thuộc thời gian.

| Chỉ số gốc, gồm hai đầu | Vai trò | Cửa sổ |
| --- | --- | ---: |
| 0–4999 | Chuẩn hóa, tự mã hóa, hiệp phương sai phần dư và SVM | 4,991 |
| 5000–5999 | Chọn epoch có MSE tái dựng thấp nhất | 991 |
| 6000–6999 | Hiệu chuẩn trên điểm bình thường | 991 |
| 7000–9999 | Đánh giá các bộ phát hiện đã cố định | 2,991 |

[Bản sao FD001 đã cố định](https://github.com/jiaxiang-cheng/PyTorch-LSTM-for-RUL-Prediction/tree/7fe94452c27843f6a7bd1f794dcfb12bfd9d92de/CMAPSSData) · [NASA C-MAPSS](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

Trình tải kiểm tra SHA-256. Khi cài thủ công, đặt `train_FD001.txt`, `test_FD001.txt` và `RUL_FD001.txt` trong `data/`, rồi bỏ qua lệnh `bench.fd001`. Mã động cơ bắt đầu lại ở tệp kiểm thử. Không ghép hai tệp theo mã này.

[Quy trình đầy đủ bằng tiếng Anh](README.md)

## Tài liệu tham khảo

H. D. Nguyen, K. P. Tran, S. Thomassey and M. Hamad (2021). [Forecasting and anomaly detection approaches using LSTM and LSTM Autoencoder techniques with the applications in supply chain management](https://doi.org/10.1016/j.ijinfomgt.2020.102282). *International Journal of Information Management*, 57, 102282.

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Ames Prognostics Data Repository, Moffett Field, CA.
