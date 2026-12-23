# GlucoCare 3 · Tra cứu và đánh giá đái tháo đường

[Giao diện máy tính](docs/ui/desktop.png) · [Giao diện điện thoại](docs/ui/mobile.png) · [Hỏi đáp](docs/ui/chat.png) · [Kết quả với dữ liệu minh họa](docs/ui/result.png)

[Kiến trúc, PEAS và kịch bản demo](docs/architecture.md) · [Kết quả thử nghiệm](docs/evaluation.json) · [Phiếu chấm 200 câu](docs/review_template.csv) · [Đồ thị tri thức](docs/ui/graph.png)

Ứng dụng Streamlit tiếng Việt kết hợp phân loại nhãn khảo sát, luật xét nghiệm, giải thích đóng góp từng biến và tra cứu tài liệu có nguồn. Chạy được tại máy với hai mô hình ML BRFSS và NHIS đang cài và kho 47 mục. Các dịch vụ ngoài đều tắt mặc định.

> Công cụ nghiên cứu cho người trưởng thành. Chưa kiểm định trên quần thể Việt Nam. Điểm khảo sát không xác nhận hoặc loại trừ bệnh, không dùng để chọn thuốc, liều hay type điều trị.

## Chạy nhanh trên Windows

Dùng PowerShell tại thư mục gốc để Streamlit đọc được `.streamlit/config.toml` và ảnh trong `static/`. Nếu `.venv312` đã có đủ thư viện thì chỉ cần lệnh cuối. Dự án dùng Python 3.12, scikit-learn 1.6.1 và Streamlit từ 1.68 đến trước 2.0.

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

1. Trong **Đánh giá**, chọn nhóm tuổi, giới tính, trình độ học vấn và nhập BMI. Bấm **Tiếp tục** để kiểm tra các lựa chọn sức khỏe và lối sống.
2. Ở bước **Xét nghiệm**, để trống các chỉ số chưa có. Kiểm tra đơn vị đo và tình trạng thai kỳ. Mở phần tiền sử nếu muốn chạy thêm NHIS.
3. Ở bước **Xác nhận**, chọn ML, DL hoặc so sánh cả hai, kiểm tra các câu trả lời rồi bấm **Phân tích**. Mục **Hướng dẫn** giải thích điểm khảo sát và giới hạn của từng mô hình.
4. Trong **Hỏi đáp**, chọn một câu gợi ý hoặc nhập câu hỏi. Nút giải thích kết quả dùng thông tin của lần đánh giá gần nhất trên máy. Có thể quay lại biểu mẫu đang điền trong cùng phiên.
5. Mở **Nghiên cứu** để đối chiếu mô hình, xem đồ thị theo nguồn, kết quả RAG, thời gian các tác tử, bài tập Q-learning và công cụ duyệt PDF. Kết quả đánh giá có nút tải PDF và lịch sử tối đa 10 lượt trong phiên.
6. Vào **Cài đặt → Xóa dữ liệu phiên** khi đổi người sử dụng. Tránh nhập định danh cá nhân hoặc dùng máy chủ công cộng cho dữ liệu sức khỏe thật.

Ảnh bác sĩ tư vấn trong `static/consultation.jpg` được tạo bằng AI để minh họa. Ảnh, biểu tượng và kiểu hiển thị được lưu trong dự án. Giao diện không cần tải ảnh hay phông chữ từ dịch vụ bên ngoài.

## Hai notebook Google Colab

Tải từng tệp lên [Google Colab](https://colab.research.google.com/) và chạy từ đầu đến cuối trong phiên riêng. Không cần khóa Kaggle, Google Drive hoặc GPU. Nếu Colab đã nạp một phiên bản sklearn khác, khởi động lại phiên sau ô cài đặt. Dữ liệu được lưu tạm trong `cdc_cache/` của máy Colab. Dành vài GB cho việc giải nén XPT. Notebook chỉ tải và xử lý khi bạn chạy. Hai gói cũ chưa chứa dữ liệu và trọng số DL. Để có gói mới, hãy chạy **Runtime → Run all** ở từng notebook, không chạy riêng ô tạo ZIP khi phiên đã bị xóa. Nếu cần thêm một bản trên Google Drive, đổi `SAVE_TO_DRIVE = True` ở ô nhập thư viện. Gói được sao lưu sau khi kiểm tra xong, không có chức năng khôi phục giữa thời gian huấn luyện. Chờ tải xong trước khi ngắt Colab. Nếu trình duyệt chặn tải tự động, mở Files trong Colab và tải tệp ZIP ở thư mục chạy.

### 1. [Phân loại ba nhãn BRFSS](notebooks/01_brfss_diabetes.ipynb)

Dùng các tệp 2017, 2019 và 2021 cho phát triển. Giữ 2023 làm test sau khi khóa quyết định. Trong lần kiểm tra dữ liệu, ba năm đầu có 1.071.254 hồ sơ đủ biến và năm test có 358.179 hồ sơ. Đây là số dòng sau lọc, chưa phải kết quả mô hình.

- `DIABETE3` hoặc `DIABETE4` mã 1 thành nhãn 2 (đái tháo đường), mã 2 hoặc 3 thành nhãn 0 (chỉ trong thai kỳ hoặc không mắc), mã 4 thành nhãn 1 (tiền đái tháo đường theo khai báo). Bỏ mã từ chối và không rõ.
- Dùng 14 trường chung gồm `HighBP, BMI, Smoker, Stroke, HeartDiseaseorAttack, PhysActivity, NoDocbcCost, GenHlth, MentHlth, PhysHlth, DiffWalk, Sex, Age, Education`. BMI tính từ `_BMI5 / 100`. Tuổi dùng nhóm BRFSS 1–13. Huyết áp cao chỉ trong thai kỳ và mã cận cao được gom vào 0. Không thêm xét nghiệm vào mô hình.
- Model cũ BRFSS 2015 vẫn chạy với 21 biến. Các tệp `evaluation_metrics.json` và `validation_leaderboard.csv` chỉ mô tả model cũ. Recall lớp 1 của lần chạy cũ là 75/695, precision 75/1.753. Không so sánh trực tiếp số liệu đó với test năm 2023 như một phép kiểm chứng cải thiện trên cùng mẫu.

### 2. [Phân biệt hai nhãn type NHIS](notebooks/02_nhis_type.ipynb)

Dùng NHIS Sample Adult 2021, 2022 và 2023 cho phát triển, 2024 cho test. Ba năm đầu có 8.242 hồ sơ đủ biến, năm test có 3.253. Dùng `DIBEV_A=1` và `DIBTYPE_A` bằng 1 hoặc 2. Loại các type khác, câu trả lời không rõ, từ chối và bản ghi thiếu dữ liệu. Không suy ra nhãn từ insulin, tuổi hoặc BMI.

- Sáu biến gồm tuổi hiện tại, tuổi lúc chẩn đoán, nhóm BMI hiện tại, giới tính, tiền sử tăng huyết áp và cholesterol cao. Hai trường tuổi giới hạn trên ở 85. Bốn nhóm BMI sử dụng các ranh giới 18,5 / 25 / 30.
- NHIS ghi nhận type do người tham gia thuật lại theo thông báo của nhân viên y tế. BMI và bệnh kèm tại thời điểm khảo sát có thể đã thay đổi sau chẩn đoán. Đây là thực nghiệm hồi cứu hai nhóm, không nhận diện MODY, thai kỳ hay type khác. Việc triển khai ở người chưa rõ type có thể gặp khác biệt lớn so với mẫu huấn luyện.
- Trong biểu mẫu, mở **Tiền sử và thử nghiệm phân loại type NHIS**. Chỉ chạy khi người lớn đánh dấu đã được chẩn đoán, chưa rõ type, có tuổi hiện tại và tuổi chẩn đoán hợp lệ, không mang thai và không khai được chẩn đoán trong thai kỳ. Nếu thiếu gói, phần BRFSS và luật vẫn hoạt động.

### Mốc đối chiếu trước khi chạy lại

| Báo cáo ML đang có | Năm test | Macro F1 | Recall lớp 1 | Precision lớp 1 |
|---|---:|---:|---:|---:|
| BRFSS · HistGB 31 sqrt | 2023 | 0,458 | 5,18% | 5,99% |
| NHIS · Extra Trees | 2024 | 0,657 | 30,65% | 46,34% |

Số liệu trên dùng quy tắc quyết định đã chọn trên validation của gói ML cũ. Lớp 1 của BRFSS là tiền đái tháo đường, còn lớp 1 của NHIS là type 1. Khi đọc gói mới, đối chiếu từng bài toán riêng, đặc biệt các nhãn hiếm. [Màn hình so sánh](docs/ui/research.png) sẽ hiển thị thêm DL khi đã cài gói mới.

### Thiết kế thực nghiệm chung

Mỗi notebook có ba bộ dữ liệu phát triển hằng năm và một bộ test muộn hơn **cùng hệ khảo sát**. Chúng không đại diện cho ba quần thể độc lập. Tách riêng train, hiệu chuẩn và validation trong từng năm theo tỷ lệ 70/15/15 có phân tầng. Chỉ dùng train để so sánh chéo, giữ lần lượt một năm trong ba năm làm kiểm tra. Giới hạn 40.000 dòng mỗi năm ở vòng so sánh nhanh. Ba cấu hình scikit-learn tốt nhất ngoài baseline được huấn luyện lại trên toàn bộ phần train.

So sánh Dummy, Logistic Regression, Decision Tree, Random Forest, Extra Trees, HistGradientBoosting và CatBoost (chỉ làm mốc so sánh chéo) cùng các cấu hình trọng số. So sánh sigmoid với điểm gốc theo log-loss trên validation, sau đó chọn hệ số chia theo từng lớp và chọn mô hình theo Macro F1, phá hòa bằng Balanced Accuracy. Quy tắc dự đoán là `argmax(p / factors)`. Điểm gộp BRFSS vẫn là `p1 + p2`. Cần xem cả precision và recall lớp hiếm. Tối ưu trên một tập validation không bảo đảm hiệu quả tối ưu ngoài mẫu.

DL dùng 5 cấu hình MLP PyTorch, so sánh độ sâu, tốc độ học, trọng số lớp và focal loss. Dùng AdamW, BatchNorm, Dropout, early stopping và hiệu chuẩn nhiệt độ. Cả hai họ dùng chung dữ liệu và cách chọn hệ số. BRFSS có thêm thí nghiệm logistic hai tầng. Các chỉ số chưa dùng trọng số thiết kế khảo sát. Hai năm test đã được xem ở lần train trước. Cần dùng mốc độc lập để xác nhận những cải tiến sau này.

### Mở ZIP sau khi chạy

| Thành phần | Nội dung |
|---|---|
| `data/raw/` | Bốn tệp ZIP nguyên gốc của CDC theo năm |
| `data/train.csv`, `data/calibration.csv`, `data/validation.csv`, `data/test.csv` | Bản ghi sau làm sạch, gồm đặc trưng, target, year và source_row. Chỉ dùng cột feature_columns để suy luận |
| `splits.json`, `results/cv_rows.csv` | Số mẫu từng lớp và chỉ mục những dòng đã dùng trong kiểm tra chéo |
| `*_model.joblib`, `*_dl.pt`, `*_dl.npz`, `*metadata.json` | ML, checkpoint PyTorch, DL suy luận NumPy, phiên bản, đặc trưng, hệ số và mã kiểm tra |
| `*_evaluation.json`, `*_cv.csv`, `*_validation.csv`, `*_subgroups.csv` | Chỉ số, ma trận, khoảng bootstrap 95%, so sánh theo năm và nhóm |
| `results/`, `figures/` | Dự đoán từng dòng, thông tin thí nghiệm, lịch sử epoch, độ quan trọng và 11 hình PNG |

Ô cuối nạp thử ML, đối chiếu đầu ra DL giữa PyTorch và NumPy, kiểm tra CRC trong ZIP, SHA-256 tệp gốc và số dòng cả bốn CSV. Hãy giữ ZIP làm hồ sơ thực nghiệm. Tránh đưa dữ liệu khảo sát lên kho mã nguồn công khai.

### Nạp gói kết quả

Dừng Streamlit và API. Giữ nguyên ZIP tự tạo trong Downloads, dùng terminal PowerShell tại gốc dự án. Có thể cài từng gói độc lập. Không cần giải nén hoặc chép ZIP vào models. Nếu Windows thêm (1) vào tên tệp mới, sửa đúng tên trong lệnh để tránh cài lại bản cũ.

```powershell
.\.venv312\Scripts\python.exe -m scripts.install_model "$HOME\Downloads\brfss_models.zip"
.\.venv312\Scripts\python.exe -m scripts.install_model "$HOME\Downloads\nhis_models.zip"
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Trình cài kiểm tra loại nhãn, cột, phiên bản và SHA-256, sao lưu tệp cũ vào `models/backups/` và chỉ chép các tệp phục vụ ứng dụng vào `models/`. Dữ liệu, biểu đồ và checkpoint PyTorch nằm trong ZIP. Ứng dụng dùng NPZ để chạy DL, không cần cài PyTorch. Với gói cũ hãy giữ ML được chọn. Nếu đã đổi đường dẫn model trong `.env`, cập nhật đường dẫn tương ứng. Chỉ mở joblib từ nguồn tin cậy vì khi nạp có thể thực thi mã. SHA-256 trong cùng gói chỉ giúp phát hiện tệp hỏng hoặc nhầm cặp model và metadata.

## Tài liệu, OCR và dịch

- Kho mặc định gồm 9 mục trong [seed_knowledge.json](data/seed_knowledge.json) và 38 mục mới trong [curated_knowledge.json](data/curated_knowledge.json). Có 26 bản tóm lược từ PDF, trong đó có các đoạn được diễn đạt lại bằng tiếng Việt từ hai tài liệu tiếng Anh, cùng 12 mục từ web. Các tóm lược chưa được chuyên gia y tế thẩm định.
- [pdf_loader.py](diabetes_app/knowledge/pdf_loader.py) ưu tiên lớp chữ, dọn ký tự lỗi và dấu in, thử OCR trang ảnh ít chữ. Lỗi từng trang được ghi vào báo cáo. Tệp bảng xoay, hình, trang ít chữ và OCR đều cần đối chiếu với bản gốc trước khi sử dụng.
- [Lần trích xuất tại máy](docs/document_evaluation.json) đã kiểm tra 4 PDF với 151 trang, trong đó 139 trang dùng lớp chữ, 7 trang dùng Tesseract và 5 trang không lấy được chữ. Phát hiện 49 vùng có thể là bảng trên 36 trang. Có 99 đoạn cần duyệt do cảnh báo trích xuất hoặc bảng. 73 đoạn chưa dịch. Chưa chạy dịch hàng loạt bằng dịch vụ ngoài. Các con số này mô tả quá trình xử lý, chưa đo độ chính xác OCR.
- Để biên tập trên máy, tự đặt mã riêng `GLUCOCARE_ADMIN_TOKEN` tối thiểu 16 ký tự trong `.env`, khởi động lại và mở **Nghiên cứu → Duyệt PDF**. Đối chiếu ảnh gốc, từng đoạn, số, đơn vị, phủ định và bảng rồi chọn duyệt hoặc thu hồi. Sau khi duyệt, ứng dụng lưu riêng bản hiệu đính gắn mã SHA-256 trong `data/reviewed_pages.json`. Khi thay PDF hoặc tạo bản nháp khác, phải duyệt lại.
- Có thể đặt `PADDLE_OCR_DIR` khi đã cài PaddleOCR 2.x và có thư mục mô hình ngoại tuyến det, rec, cls phù hợp tiếng Việt. Mặc định chỉ dùng Tesseract. Chạy `python -m scripts.evaluate_documents` để thống kê, thêm `--reference ban_chep.json` với JSON ánh xạ ID trang sang bản chép tay để đo CER và WER. Khi thiếu bản chép, hai chỉ số để trống.
- Cài dữ liệu ngôn ngữ Tesseract `vie` và `eng` nếu cần OCR. Dùng dấu `/` trong đường dẫn Windows, ví dụ `TESSDATA_DIR="C:/Program Files/Tesseract-OCR/tessdata"`.

```powershell
# Chỉ trích xuất tại máy
.\.venv312\Scripts\python.exe -m scripts.ingest_knowledge
# Nạp đồ thị và toàn văn đã chọn vào Neo4j, không cần Gemini
.\.venv312\Scripts\python.exe -m scripts.ingest_knowledge --graph-only
# Gửi các đoạn cần dịch tới Gemini, tạo bản nháp và lưu bộ nhớ đệm SQLite
.\.venv312\Scripts\python.exe -m scripts.ingest_knowledge --translate
# Tạo embedding trên Gemini và cập nhật kho đã chọn vào Neo4j
.\.venv312\Scripts\python.exe -m scripts.ingest_knowledge --publish
```

Hai cờ `--translate` và `--publish` có thể dùng cùng nhau và có thể phát sinh phí API. CLI ưu tiên cờ `--translate` kể cả khi `.env` cũ bật dịch. Bản nháp dùng [glossary](data/medical_glossary_en_vi.json), kiểm tra thứ tự số, đơn vị và dấu so sánh. Đoạn bị nghi sai dùng lại nguyên văn. Lỗi dịch khiến các đoạn còn lại giữ bản gốc. Kết quả nằm trong `data/processed/pdf_documents.json` và `pdf_ingestion_report.json`. Với nội dung mới hãy đối chiếu bản gốc, sau đó thêm bản tóm lược có tên tệp và trang vào `curated_knowledge.json` hoặc dùng [hướng dẫn duyệt trang](data/documents/README.md). Khởi động lại ứng dụng để đọc kho mới.

## Quyền riêng tư và kiến trúc

- [CoordinatorAgent](diabetes_app/agents/coordinator.py) điều phối kiểm tra đầu vào, BRFSS, luật, NHIS tùy chọn và phát hiện kết quả cần xem xét lại. Luồng đánh giá mặc định tra cứu tại máy. Chỉ khi bật Neo4j và đánh dấu đồng ý riêng ở bước xác nhận thì ứng dụng mới gửi các mã chủ đề tới Neo4j. Mã chủ đề cũng có thể tiết lộ mối quan tâm sức khỏe. Giải thích điểm gộp dùng 32 hoán vị Shapley so với một hồ sơ cố định (trung vị train cho model mới, hồ sơ minh họa cho model cũ). Kết quả phụ thuộc hồ sơ tham chiếu, không suy ra nguyên nhân bệnh.
- [Truy xuất](diabetes_app/knowledge/retrieval.py) chuẩn hóa chữ Việt có và không dấu, kết hợp BM25, TF-IDF ký tự, chủ đề và quan hệ đồ thị bằng RRF rồi xếp hạng lại. Có thể bật thêm mã hóa ngữ nghĩa tại máy hoặc dùng Gemini. Neo4j lưu `Chunk → Source`, `Chunk → Topic` và liên kết type. Kết quả đồ thị phải khớp ID cùng văn bản đang hoạt động. [Cypher](neo4j/DB_diabet.cypher) hỗ trợ kiểm tra quan hệ. Script không xóa toàn bộ kho cũ.
- Bật Neo4j cho phép gửi truy vấn tới máy chủ đã cấu hình. Bật Gemini có thể gửi câu hỏi và toàn bộ đoạn trong kho để tạo vector. Bật Groq gửi câu hỏi hiện tại và các bằng chứng. Không ghép hồ sơ hoặc lịch sử vào prompt ngoài. Nội dung bạn tự gõ trong câu hỏi vẫn có thể được gửi đi. Các câu hỏi tiếp nối dùng ngữ cảnh cục bộ để tra cứu.
- [Kiểm chứng](diabetes_app/agents/explanation.py) chỉ chấp nhận nguyên câu có trong bằng chứng và chỉ số nguồn hợp lệ. Khi Groq lỗi, dùng trích đoạn cục bộ. Đối chiếu nguyên văn không chứng minh đoạn trích luôn đủ bối cảnh. Bộ lọc tình huống khẩn hoặc yêu cầu liều thuốc chỉ là luật từ khóa. Nhật ký `logs/agent_trace.jsonl` ghi trạng thái và mã yêu cầu, không ghi hồ sơ thô.
- Nếu cần dịch vụ ngoài, điền các trường tương ứng từ [.env.example](.env.example) vào `.env` tại máy. Không tải `.env` lên Colab, Git hoặc chia sẻ cùng dự án. Tham khảo [Gemini Embedding](https://ai.google.dev/gemini-api/docs/embeddings), [Gemini models](https://ai.google.dev/gemini-api/docs/models) và [Groq models](https://console.groq.com/docs/models).

## API và Docker

Từ thư mục gốc, chạy `.\.venv312\Scripts\python.exe -m uvicorn diabetes_app.api:app --host 127.0.0.1 --port 8000 --no-access-log`. Xem [schema và thử API](http://127.0.0.1:8000/docs). `GET /health` kiểm tra sự hiện diện của tệp, `GET /graph?entity=type1&depth=2` trả đồ thị, `POST /ask` nhận trường question và `POST /assess` nhận features, clinical, type_info, family. API xử lý trên máy và chưa có xác thực người dùng. Chỉ dùng trên localhost với dữ liệu thử.

```powershell
docker compose up --build -d
docker compose ps
docker compose down
```

Giao diện ở [localhost:8501](http://localhost:8501), API ở cổng 8000. Image không chứa .env, PDF, dữ liệu xử lý, logs hoặc trọng số. Compose gắn models chỉ đọc và logs để ghi. Muốn dùng dịch vụ graph trong Compose, đặt GLUCO_GRAPH_PASSWORD riêng trong .env, chạy `docker compose --profile graph up -d`, chờ Neo4j khởi động rồi chạy `docker compose exec ui python -m scripts.ingest_knowledge --graph-only`. Dùng `docker compose --profile graph down` để dừng. Biên tập PDF nên chạy trực tiếp trên máy. Đặt GLUCOCARE_FONT trỏ tới tệp TTF có tiếng Việt khi máy không có sẵn Arial hoặc DejaVu Sans.

## Kiểm tra

```powershell
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
.\.venv312\Scripts\python.exe -m scripts.evaluate_rag
.\.venv312\Scripts\python.exe -m scripts.evaluate_system
.\.venv312\Scripts\python.exe -m scripts.evaluate_documents
```

[30 câu kiểm tra](tests/rag_cases.json) gồm 24 câu có nguồn chấp nhận và 6 câu kỳ vọng từ chối. Script báo Hit@1, Hit@5, MRR@5, tỷ lệ từ chối và thời gian chạy. Bộ này được dùng để sửa truy xuất cục bộ. Không dùng làm thước đo độc lập về độ chính xác y khoa, chất lượng dịch, Gemini, Groq hay Neo4j.

[Báo cáo mở rộng](docs/architecture.md) mô tả bộ 200 câu, 7 cấu hình truy xuất, 5 cấu hình tác tử và cách chấm thủ công. Kiểm thử ZIP dùng dữ liệu giả lập để chạy ô đóng gói, không chạy train. Kết quả mô hình thật sẽ do bạn tạo trên Colab.

## Nguồn đã dùng

### Bốn PDF trong dự án

Các số trang dưới đây theo thứ tự trang trong tệp PDF, tính từ 1.

- [Boston Medical Center · Sách tài nguyên về bệnh tiểu đường (2024)](data/pdf/BMC_Diabetes_Handout_2024_vie.pdf) — trang 8, 9, 10, 12, 14, 17, 19, 29, 31, 45, 46, 48, 50, 55.
- [Hội Người giáo dục bệnh Đái tháo đường Việt Nam · Cẩm nang về bệnh đái tháo đường (2019)](data/pdf/Cam%20nang%20benh%20dai%20thao%20duong-23-9-1707842227.pdf) — trang 11, 16, 35, 44.
- [The Hospital of Central Connecticut · Your Guide to Diabetes Self-Care](data/pdf/diabetes_patient_education_materials.pdf) — trang 4, 6, 15, 16, 18, 19.
- [S. Grunbaum · Understanding Diabetes Mellitus Causes, Symptoms, and Complications (2023)](data/pdf/Understanding_Diabetes_Mellitus_Causes_Symptoms_an.pdf) — trang 1, 4.

### Tài liệu y khoa trên web bổ sung

- [NIDDK · Xét nghiệm và chẩn đoán](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis)
- [MedlinePlus • National Library of Medicine · C-peptide](https://medlineplus.gov/lab-tests/c-peptide-test/)
- [CDC · Chăm sóc bàn chân](https://www.cdc.gov/diabetes/diabetes-complications/diabetes-and-your-feet.html)
- [CDC · Nhiễm toan ceton](https://www.cdc.gov/diabetes/about/diabetic-ketoacidosis.html)
- [CDC · Lập kế hoạch bữa ăn](https://www.cdc.gov/diabetes/healthy-eating/diabetes-meal-planning.html)
- [WHO · Đái tháo đường và biến chứng](https://www.who.int/news-room/fact-sheets/detail/diabetes)
- [NIDDK · Đái tháo đường đơn gen](https://www.niddk.nih.gov/health-information/diabetes/overview/what-is-diabetes/monogenic-neonatal-mellitus-mody)
- [NIDDK · Theo dõi glucose liên tục](https://www.niddk.nih.gov/health-information/diabetes/overview/managing-diabetes/continuous-glucose-monitoring)
- [NIDDK · Hạ đường huyết](https://www.niddk.nih.gov/health-information/diabetes/overview/preventing-problems/low-blood-glucose-hypoglycemia)

### Tám tệp khảo sát CDC dùng trong hai notebook

- BRFSS 2017 · [Tài liệu và bảng mã](https://www.cdc.gov/brfss/annual_data/annual_2017.html) · [Tệp XPT](https://www.cdc.gov/brfss/annual_data/2017/files/LLCP2017XPT.zip)
- BRFSS 2019 · [Tài liệu và bảng mã](https://www.cdc.gov/brfss/annual_data/annual_2019.html) · [Tệp XPT](https://www.cdc.gov/brfss/annual_data/2019/files/LLCP2019XPT.zip)
- BRFSS 2021 · [Tài liệu và bảng mã](https://www.cdc.gov/brfss/annual_data/annual_2021.html) · [Tệp XPT](https://www.cdc.gov/brfss/annual_data/2021/files/LLCP2021XPT.zip)
- BRFSS 2023 · [Tài liệu và bảng mã](https://www.cdc.gov/brfss/annual_data/annual_2023.html) · [Tệp XPT](https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip)
- NHIS 2021 · [Bảng mã người lớn](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2021/Adult-codebook.pdf) · [Tệp CSV](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2021/adult21csv.zip)
- NHIS 2022 · [Bảng mã người lớn](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2022/Adult-codebook.pdf) · [Tệp CSV](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2022/adult22csv.zip)
- NHIS 2023 · [Bảng mã người lớn](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2023/Adult-codebook.pdf) · [Tệp CSV](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2023/adult23csv.zip)
- NHIS 2024 · [Bảng mã người lớn](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2024/Adult-codebook.pdf) · [Tệp CSV](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2024/adult24csv.zip)

### Nguồn của kho ban đầu

- [American Diabetes Association, Diabetes Care 2026](https://diabetesjournals.org/care/article/49/Supplement_1/S27/163926/2-Diagnosis-and-Classification-of-Diab)
- [National Institute of Diabetes and Digestive and Kidney Diseases](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis)
- [National Institute of Diabetes and Digestive and Kidney Diseases](https://www.niddk.nih.gov/health-information/diabetes/overview/preventing-type-2-diabetes)
- [Centers for Disease Control and Prevention, BRFSS 2015](https://www.cdc.gov/brfss/annual_data/annual_2015.html)
- [World Health Organization (WHO)](https://www.who.int/en/news-room/fact-sheets/detail/diabetes)
- [Centers for Disease Control and Prevention (CDC)](https://www.cdc.gov/diabetes/about/)
- [National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK/NIH)](https://www.niddk.nih.gov/health-information/diabetes/overview/symptoms-causes)
- [Centers for Disease Control and Prevention (CDC)](https://www.cdc.gov/diabetes/about/about-type-2-diabetes.html)
