# Mô hình cục bộ

Bản gốc có `diabetes_model.joblib` và `model_metadata.json` cho BRFSS 2015 (21 cột, scikit-learn 1.6.1). `evaluation_metrics.json` và `validation_leaderboard.csv` chỉ thuộc lần huấn luyện cũ.

Hai notebook trong [notebooks](../notebooks/) tạo hai gói ZIP riêng. Dùng `python -m scripts.install_model brfss_models.zip` hoặc `python -m scripts.install_model nhis_models.zip` khi đã dừng ứng dụng.

- BRFSS mới dùng 14 cột, thay cặp tệp BRFSS cũ. Báo cáo mới mang tiền tố `diabetes_`.
- NHIS dùng 6 cột, đọc `type_model.joblib` và `type_metadata.json`. Chỉ suy luận hai nhãn khảo sát type ở người lớn đã được chẩn đoán. Báo cáo mang tiền tố `type_`.
- Chỉ cài gói tự huấn luyện. Các bản sao cũ nằm trong `backups/`. Khôi phục đồng thời cả model và metadata tương ứng.

## Gói ML và DL từ Colab

Mỗi notebook mới sinh một gói cho cả hai họ mô hình. Trọng số suy luận nơ-ron là `diabetes_dl.npz` hoặc `type_dl.npz`. Metadata của cùng bài toán chứa cấu hình DL và SHA-256. Ứng dụng dùng NumPy để suy luận. Các tệp `.pt`, ZIP nguồn CDC, CSV train/calibration/validation/test, dự đoán và biểu đồ được giữ trong ZIP tải về. Trình cài chỉ lấy tệp cần thiết cho ứng dụng. Không đưa dữ liệu khảo sát vào thư mục này.

Hai mô hình ML cài trước khi nâng cấp vẫn hoạt động độc lập. Lúc đó mục **Nghiên cứu → Mô hình** hiển thị số liệu cũ và ghi rõ chưa có DL. Sau khi cài gói mới, khởi động lại cả giao diện và API để tránh dùng chỉ mục hoặc thông tin phiên cũ.
