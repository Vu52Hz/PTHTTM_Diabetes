# Mô hình cục bộ

Dừng ứng dụng rồi dùng PowerShell ở thư mục gốc. Giữ nguyên ZIP trong Downloads. Xem [hướng dẫn cài](../README.md#nạp-gói-kết-quả) để kiểm tra và cài theo lô hoặc cài một gói riêng.

```powershell
.\.venv312\Scripts\python.exe -m scripts.install_model "$HOME\Downloads\nhanes_models.zip"
```

| Bài toán | ML | MLP | Metadata | Thí nghiệm |
|---|---|---|---|---|
| BRFSS | `diabetes_model.joblib` | `diabetes_dl.npz` | `model_metadata.json` | `diabetes_research/` |
| NHIS | `type_model.joblib` | `type_dl.npz` | `type_metadata.json` | `type_research/` |
| NHANES | `nhanes_model.joblib` | `nhanes_dl.npz` | `nhanes_metadata.json` | `nhanes_research/` |

Báo cáo theo từng tiền tố gồm `*_evaluation.json`, `*_cv.csv`, `*_validation.csv` và `*_subgroups.csv`. Các tệp `evaluation_metrics.json` và `validation_leaderboard.csv` thuộc lần huấn luyện cũ BRFSS 2015.

- Chỉ dùng gói tin cậy do bạn tự huấn luyện. Trình cài có thể nạp joblib ngay cả trong chế độ kiểm tra.
- Mỗi thư mục nghiên cứu riêng có danh sách tệp, mã SHA-256, trọng số tổ hợp và hệ số chọn lớp. Chọn **So sánh ML và DL** rồi bật so sánh thêm để chạy các mô hình này.
- Thư mục `backups/` giữ bản trước mỗi lần thay đổi. Cách đơn giản để quay lại là cài lại đúng ZIP cũ của bài toán. Nếu khôi phục từ bản sao lưu, dùng trọn bộ tệp và thư mục cùng phiên bản, tránh trộn báo cáo, metadata và trọng số.
- Giữ dữ liệu khảo sát, bảng dự đoán và biểu đồ trong ZIP. Khởi động lại giao diện và API sau khi đổi mô hình.
