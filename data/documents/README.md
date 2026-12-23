# Chọn nội dung cho kho tri thức

Tài liệu Markdown và TXT tại đây được nạp trực tiếp (trừ README.md). Tiêu đề lấy từ dòng bắt đầu bằng #. Chỉ lưu tài liệu đã được phép sử dụng. Bật Gemini có thể gửi toàn văn các đoạn đã nạp ra ngoài.

## Thêm PDF

1. Đặt tệp trong `data/pdf/`, chạy `python -m scripts.ingest_knowledge` tại thư mục gốc. Thêm `--translate` khi đồng ý gửi văn bản tới Gemini.
2. Mở `data/processed/pdf_ingestion_report.json` để xem trang thiếu chữ, cảnh báo và lỗi. Đối chiếu số liệu, đơn vị, phủ định, bảng và thứ tự cột trong `data/processed/pdf_documents.json` với bản gốc.
3. Nên thêm bản tóm lược vào `data/curated_knowledge.json` theo cấu trúc có sẵn. Mỗi mục cần ID riêng, nguồn, tiêu đề, trang hoặc URL và chủ đề. Khi thay PDF phải rà soát lại liên kết trang.
4. Nếu cần dùng nguyên trang đã rà soát, lưu `data/approved_pdf_pages.json` dạng đối tượng ánh xạ từ `id` của trang sang SHA-256 của bản ghi trang đã xem. Với biến Python `doc` là bản ghi trang, giá trị là `hashlib.sha256(json.dumps(doc, ensure_ascii=False, sort_keys=True).encode()).hexdigest()`. Nội dung đổi sẽ làm mất hiệu lực xác nhận. Trang `review_required` không được nạp nguyên trang.
5. Khởi động lại ứng dụng. Nếu muốn đồng bộ kho đã chọn sang Neo4j, dùng `python -m scripts.ingest_knowledge --publish` với cấu hình tương ứng. Dùng kèm `--translate` nếu cần tái tạo bản dịch theo cùng cấu hình.

## Duyệt trong GlucoCare

Trên máy cá nhân, đặt `GLUCOCARE_ADMIN_TOKEN` tối thiểu 16 ký tự trong .env rồi khởi động lại. Vào **Nghiên cứu → Duyệt PDF** để xem trang, so sánh đoạn, chỉnh văn bản và duyệt. Các bản duyệt qua giao diện lưu ở `data/reviewed_pages.json`. Nút thu hồi chỉ áp dụng cho bản duyệt này. Nếu từng ghi ID trong danh sách phê duyệt thủ công ở bước 4, cần xóa cả mục đó để thu hồi hoàn toàn.

Nên kiểm tra lại câu phủ định, thuật ngữ y khoa và bảng bằng mắt. Nếu bản OCR sai số hoặc sai thứ tự, chưa duyệt nguyên trang. Hãy sửa bản nguồn rồi trích xuất lại, hoặc viết tóm lược có số trang sau khi đối chiếu. Muốn đồng bộ văn bản đã duyệt và đồ thị mà không gọi Gemini thì dùng `python -m scripts.ingest_knowledge --graph-only`.
