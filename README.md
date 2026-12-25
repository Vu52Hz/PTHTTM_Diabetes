# GlucoCare 3 · Tra cứu và đánh giá đái tháo đường

[Giao diện máy tính](docs/ui/desktop.png) · [Giao diện điện thoại](docs/ui/mobile.png) · [Hỏi đáp](docs/ui/chat.png) · [Kết quả với dữ liệu minh họa](docs/ui/result.png)

[Kiến trúc, PEAS và kịch bản demo](docs/architecture.md) · [Kết quả thử nghiệm](docs/evaluation.json) · [Phiếu chấm 200 câu](docs/review_template.csv) · [Đồ thị tri thức](docs/ui/graph.png)

Ứng dụng Streamlit tiếng Việt kết hợp phân loại nhãn khảo sát, luật xét nghiệm, giải thích đóng góp từng biến và tra cứu tài liệu có nguồn. Hỗ trợ ba gói Colab độc lập cho BRFSS, NHIS và NHANES. Kho tài liệu cục bộ gồm 51 mục. Các dịch vụ ngoài đều tắt mặc định.

> Công cụ nghiên cứu cho người trưởng thành. Chưa kiểm định trên quần thể Việt Nam. Điểm khảo sát không xác nhận hoặc loại trừ bệnh, không dùng để chọn thuốc, liều hay type điều trị.

## Chạy nhanh trên Windows

Dùng PowerShell tại thư mục gốc để Streamlit đọc được `.streamlit/config.toml` và ảnh trong `static/`. Nếu `.venv312` đã có đủ thư viện thì chỉ cần lệnh cuối. Dự án dùng Python 3.12, scikit-learn 1.6.1 và Streamlit từ 1.68 đến trước 2.0.

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

1. Trong **Đánh giá**, chọn nhóm tuổi, giới tính, trình độ học vấn và nhập BMI. Bấm **Tiếp tục** để kiểm tra các lựa chọn sức khỏe và lối sống.
2. Ở bước **Xét nghiệm**, để trống các chỉ số chưa có. Kiểm tra đơn vị đo và tình trạng thai kỳ. Nếu muốn chạy thêm mô hình, nhập tuổi theo năm và xác nhận tiền sử chẩn đoán. Mở mục NHIS để thử phân loại type hoặc NHANES để ước tính nhóm HbA1c.
3. Ở bước **Xác nhận**, chọn ML, DL hoặc so sánh cả hai, kiểm tra các câu trả lời rồi bấm **Phân tích**. Mục **Hướng dẫn** giải thích điểm khảo sát và giới hạn của từng mô hình.
4. Trong **Hỏi đáp**, chọn một câu gợi ý hoặc nhập câu hỏi. Nút giải thích kết quả dùng thông tin của lần đánh giá gần nhất trên máy. Có thể quay lại biểu mẫu đang điền trong cùng phiên.
5. Mở **Nghiên cứu** để đối chiếu mô hình, xem đồ thị theo nguồn, kết quả RAG, thời gian các tác tử, bài tập Q-learning và công cụ duyệt PDF. Kết quả đánh giá có nút tải PDF và lịch sử tối đa 10 lượt trong phiên.
6. Vào **Cài đặt → Xóa dữ liệu phiên** khi đổi người sử dụng. Tránh nhập định danh cá nhân hoặc dùng máy chủ công cộng cho dữ liệu sức khỏe thật.

Ảnh bác sĩ tư vấn trong `static/consultation.jpg` được tạo bằng AI để minh họa. Ảnh, biểu tượng và kiểu hiển thị được lưu trong dự án. Giao diện không cần tải ảnh hay phông chữ từ dịch vụ bên ngoài.

## Q-learning và điều phối

Một bảng Q dùng chung cho đánh giá hồ sơ và bài ôn tập tự chọn. Xem **Nhật ký xử lý** dưới kết quả để theo dõi từng hành động. Mục **Nghiên cứu → Bài tập** có bảng Q, đường học và đối chứng với bốn chính sách. Có thể chạy lại riêng phần mô phỏng bằng `python -m scripts.evaluate_policy`. [Thiết kế và giới hạn](docs/architecture.md) được mô tả trong tài liệu kiến trúc.

## Ba notebook Google Colab

Tải từng tệp trong [notebooks](notebooks/) lên Google Colab, dùng phiên riêng và chọn **Runtime → Run all**. Nên dùng GPU. Tất cả các notebook tự tải dữ liệu công khai, chạy ML, DL, so sánh ensemble rồi tạo ZIP. Để Colab tải tệp lớn, cần đủ dung lượng trống và cho phép trình duyệt tải xuống. Có thể lấy ZIP trong Files nếu tự động tải bị chặn.

- Ở ô cấu hình sau khi cài thư viện, đặt `SAVE_TO_DRIVE=True` ngay từ lần chạy đầu nếu cần khôi phục. Khi bị ngắt, mở lại cùng notebook, cùng Drive, `RUN_ID` và cấu hình, chạy lại tất cả. Dữ liệu được tải và kiểm tra lại. Các lượt CV, ứng viên và mạng nâng cao đã lưu được dùng lại. MLP lưu trạng thái mỗi ba epoch và khi dừng. Một bước chưa kịp lưu sẽ chạy lại. Nếu sửa mã, đổi `RUN_ID`. Mặc định tiến độ chỉ lưu trong máy ảo.
- Đặt `FAST=True` nếu muốn thử quy trình ngắn, bỏ Optuna và các kiến trúc nâng cao. Để mặc định khi lấy kết quả báo cáo. Nếu Colab báo phiên bản sklearn cũ, hãy khởi động lại runtime sau ô cài thư viện. Chỉ mở checkpoint từ thư mục cá nhân bạn đã tạo.
- Ứng dụng tiếp tục dùng mô hình đã cài cho đến khi bạn nạp ZIP. Trình cài đọc được cả ba gói ML/MLP và các mô hình bổ sung trong `research/` tương ứng với bảng `results/test_scores.csv`.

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

### 3. [Phân nhóm HbA1c trong NHANES](notebooks/03_nhanes_screening.ipynb)

Phát triển trên ba chu kỳ 2013–14, 2015–16 và 2017–03/2020, đánh giá trên 08/2021–08/2023. Ghép tám bảng theo SEQN trong mỗi chu kỳ. Cột source_row ở đây giữ SEQN. Loại người khai đang mang thai hoặc đã được chẩn đoán ĐTĐ. Trường thai kỳ thiếu không cho phép xác định tình trạng thật. So sánh hai bộ đặc trưng trên cùng mẫu đủ biến, có hoặc không có HDL và cholesterol toàn phần. Mục tiêu là nhóm của một lần đo HbA1c theo mốc 5,7%. HbA1c và câu hỏi tạo nhãn không được đưa vào mô hình. Xem [CDC GHB](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/GHB_L.htm), [các bảng xét nghiệm](https://wwwn.cdc.gov/nchs/nhanes/search/DataPage.aspx?Component=Laboratory&Cycle=2021-2023) và [NIDDK](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis). Kết quả chỉ phục vụ học tập.

Trong **Xét nghiệm → NHANES**, chọn chạy thử khi từ 20 tuổi, xác nhận chưa được chẩn đoán, hiện không mang thai, chưa có HbA1c và không chọn NHIS. Nhập vòng eo (cm), HDL và cholesterol toàn phần (mg/dL). Ứng dụng dùng tuổi theo năm với mức trần 80 và lấy giới tính, BMI, hút thuốc, huyết áp từ hai bước đầu. Không thay HDL hay cholesterol bằng cờ HighChol. Khi thiếu số đo hoặc đã nhập HbA1c, hệ thống nêu lý do bỏ qua NHANES và vẫn đối chiếu luật xét nghiệm. Điểm lớp 1 ước tính khả năng thuộc nhóm HbA1c ≥ 5,7%. Xem riêng hiệu quả ở người 20–39 tuổi trong **Nghiên cứu → Mô hình → NHANES**.

Với API `POST /assess`, giữ các trường BRFSS trong `features`. Đặt `type_info.request_nhanes_model=true`, `type_info.already_diagnosed=false`, `type_info.age_years` là tuổi theo năm và `clinical.pregnant=false`. Ba số đo nằm trong `clinical.waist_cm`, `clinical.hdl_mg_dl`, `clinical.total_cholesterol_mg_dl`. Kết quả gồm `nhanes_prediction`, `nhanes_skip`, `model_warnings` và `comparison.nhanes`. Có thể chọn `family="compare"` và `include_experiments=true` để xem thêm `experiments`.

### Mốc tham chiếu từ lần huấn luyện trước

| Mô hình | Test | Macro F1 | Recall lớp 1 | Precision lớp 1 |
|---|---:|---:|---:|---:|
| BRFSS · HistGB 31 sqrt | 2023 | 0,4578 | 5,18% | 5,99% |
| BRFSS · MLP-weighted | 2023 | 0,4562 | 9,92% | 4,85% |
| NHIS · HistGB 15 sqrt | 2024 | 0,6685 | 35,16% | 44,67% |
| NHIS · MLP-weighted | 2024 | 0,6596 | 32,58% | 44,30% |

### Thiết kế thực nghiệm

- BRFSS giữ mô hình 14 biến và nhãn V1 làm mốc. Thí nghiệm V2 dùng [module tiền tiểu đường của CDC](https://www.cdc.gov/brfss/questionnaires/pdf-ques/2023-BRFSS-Questionnaire-508.pdf#page=50). So sánh V1/V2 trên cùng các dòng có thông tin module, nhóm mắc ĐTĐ ở bang có module và cùng bộ biến cơ bản hoặc mở rộng. Không đồng nhất việc không được hỏi với trả lời âm tính. V2 có phạm vi mẫu và mục tiêu khác V1. Có thêm phân loại nhị phân, hai tầng và One-vs-Rest.
- NHIS dùng [DIABTYPE của BRFSS](https://www.cdc.gov/brfss/questionnaires/pdf-ques/2023-BRFSS-Questionnaire-508.pdf#page=52) để đánh giá chuyển nguồn đối với mô hình học riêng NHIS. Nhánh gộp dùng BRFSS trong train và đánh giá trên NHIS 2024. Một nhánh bỏ tuổi chẩn đoán để đo mức phụ thuộc vào đặc trưng này.
- Chia theo năm trong từng nguồn với 70% train, 15% hiệu chuẩn, 15% validation. So sánh chéo theo nhóm năm trên train, tối đa 40.000 dòng mỗi năm. CatBoost, LightGBM và XGBoost là đối chứng CV. Chọn ba ứng viên sklearn ngoài Dummy, so sánh điểm gốc, sigmoid và isotonic. Chốt hệ số theo Macro F1 rồi Balanced Accuracy trên validation, dùng `argmax(p/factors)`. Điểm gộp BRFSS là p1 + p2.
- Năm MLP có early stopping, trọng số lớp, focal loss và hiệu chuẩn nhiệt độ. So sánh thêm mạng phần dư, FT-Transformer thu gọn, TabNet, soft voting, trọng số theo log-loss và stacking. Validation của tầng kết hợp tách phần học trọng số khỏi phần chọn ngưỡng. Thực nghiệm bổ sung dùng ba seed và 2.000 mẫu bootstrap từ ma trận nhầm lẫn. Chỉ số mô tả mẫu chưa dùng trọng số thiết kế khảo sát. BRFSS 2023 và NHIS 2024 đã được xem ở vòng trước, cần tập mới để xác nhận các thay đổi.

### Mở ZIP sau khi chạy

| Thành phần | Nội dung |
|---|---|
| `data/raw/` | Bốn ZIP theo năm hoặc chu kỳ. Mỗi ZIP của NHANES chứa 8 XPT gốc. NHIS lưu thêm BRFSS ở `data/external/` |
| `data/train.csv`, `data/calibration.csv`, `data/validation.csv`, `data/test.csv` | Bản ghi sau làm sạch, gồm đặc trưng, target, year và source_row. Chỉ dùng cột feature_columns để suy luận |
| `splits.json`, `results/cv_rows.csv` | Số mẫu từng lớp và chỉ mục những dòng đã dùng trong kiểm tra chéo |
| `*_model.joblib`, `*_dl.pt`, `*_dl.npz`, `*metadata.json` | ML, checkpoint PyTorch, DL suy luận NumPy, phiên bản, đặc trưng, hệ số và mã kiểm tra |
| `*_evaluation.json`, `*_cv.csv`, `*_validation.csv`, `*_subgroups.csv` | Chỉ số, ma trận, khoảng bootstrap 95%, so sánh theo năm và nhóm |
| `results/`, `figures/`, `research/` | Dự đoán từng dòng, dữ liệu thí nghiệm phụ, lịch sử epoch, độ quan trọng, 16 hình PNG và mô hình nghiên cứu |

Ô cuối nạp thử ML, đối chiếu đầu ra DL giữa PyTorch và NumPy, kiểm tra CRC trong ZIP, SHA-256 tệp gốc và số dòng cả bốn CSV. Hãy giữ ZIP làm hồ sơ thực nghiệm. Tránh đưa dữ liệu khảo sát lên kho mã nguồn công khai.

### Nạp gói kết quả

Dừng Streamlit và API. Giữ nguyên các ZIP tự tạo trong Downloads. Mở PowerShell tại gốc dự án. Bỏ đường dẫn của bài toán bạn muốn giữ nguyên, ví dụ NHIS. Kiểm tra đúng tên nếu Windows thêm `(1)`.

```powershell
$py = ".\.venv312\Scripts\python.exe"
$zips = @(
    "$HOME\Downloads\brfss_models.zip"
    "$HOME\Downloads\nhis_models.zip"
    "$HOME\Downloads\nhanes_models.zip"
)
& $py -m scripts.install_model --check @zips
& $py -m scripts.install_model @zips
if ($LASTEXITCODE -eq 0) { & $py -m streamlit run app.py }
```

Tùy chọn `--check` kiểm tra trong thư mục tạm. Lệnh cài kiểm tra lại từng gói trước khi thay tệp, bao gồm phiên bản, cột, thứ tự nhãn, SHA-256 và chạy thử ML/MLP trên hồ sơ tham chiếu khi có. Chỉ dùng ZIP tự tạo và tin cậy, kể cả khi dùng `--check`, vì nạp joblib có thể thực thi mã. Các mã kiểm tra trong ZIP chỉ giúp phát hiện tệp hỏng hoặc nhầm cặp.

Mỗi ZIP được chọn sẽ thay cả cặp ML/DL, báo cáo và thí nghiệm cùng bài toán. Bản cũ nằm trong `models/backups/<thời điểm>/`. Khi thay tệp gặp lỗi I/O, trình cài hoàn tác các tệp của lần cài đó. Dữ liệu khảo sát, biểu đồ và checkpoint MLP gốc vẫn nằm trong ZIP. Nếu tùy chỉnh đường dẫn trong `.env`, trỏ lại các tệp tương ứng trong `models/`. Khởi động lại API nếu đang dùng.

### So sánh các mô hình bổ sung

Chọn **Xác nhận → So sánh ML và DL → So sánh thêm các mô hình nghiên cứu trong ZIP**. Các tổ hợp, mô hình scikit-learn và MLP dạng NPZ chạy với thư viện mặc định. Để chạy cả Residual MLP, FT-Transformer thu gọn và TabNet trên CPU, cài thêm một lần trong môi trường dự án.

```powershell
.\.venv312\Scripts\python.exe -m pip install -r requirements-research.txt
```

Nếu chưa cài thư viện bổ sung, giao diện báo tên các mạng bị bỏ qua. Điểm thử nghiệm áp dụng hệ số chọn lớp của từng mô hình trong báo cáo Colab. Chúng tách riêng khỏi tư vấn, cảnh báo và giải thích chính. Các thí nghiệm thay đổi nhãn BRFSS V1/V2 hoặc chỉ đánh giá tập con vẫn để trong notebook.

## Nạp kho đã biên tập vào Neo4j, bỏ qua OCR và dịch

Chọn `--curated-only` để lấy văn bản từ [seed_knowledge.json](data/seed_knowledge.json) và [curated_knowledge.json](data/curated_knowledge.json). Các thực thể và quan hệ lấy từ [graph.py](diabetes_app/knowledge/graph.py) và [graph.csv](data/graph.csv). Lệnh bỏ qua PDF, bản nháp trong `data/processed`, các trang duyệt riêng và tệp văn bản bổ sung trong `data/documents`. Không kết hợp với `--translate`. Nếu chỉ chạy `--publish` thì quy trình cũ vẫn xử lý PDF.

**1. Xem trước tại máy.** Mở PowerShell ở thư mục gốc. Dùng đường dẫn tới Python đã cài thư viện của dự án. Ví dụ sau dùng `.venv`, có thể đổi sang `.venv312` nếu bạn dùng môi trường đó.

```powershell
$env:PYTHONUTF8 = "1"
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.ingest_knowledge --curated-only
```

Lệnh này không cần khóa API hoặc kết nối Neo4j. Với dữ liệu và kích thước đoạn hiện tại, kết quả là 51 đoạn, 24 nguồn, 40 chủ đề, 41 thực thể y khoa và 49 quan hệ giữa các thực thể. Bước kiểm tra đối chiếu mã minh chứng với kho văn bản. Độ chính xác nội dung cần được kiểm tra riêng với nguồn gốc.

**2. Bật Neo4j rồi chọn một trong hai lệnh dưới đây.** Kiểm tra `NEO4J_URI`, `NEO4J_DATABASE`, `NEO4J_USERNAME` và `NEO4J_PASSWORD` trong `.env` trước khi ghi.

```powershell
# Văn bản, tìm kiếm toàn văn và đồ thị. Không gọi Gemini.
& $py -m scripts.ingest_knowledge --curated-only --graph-only

# Hoặc nạp các phần trên kèm vector để tìm theo nghĩa. Cần GEMINI_API_KEY.
& $py -m scripts.ingest_knowledge --curated-only --publish
```

Với `--curated-only --publish`, Gemini nhận tiêu đề và nội dung từng đoạn để tạo vector. Bước này có thể phát sinh phí API. Chế độ `--graph-only` giữ vector cũ nếu tiêu đề và nội dung không đổi, bỏ vector đã lỗi thời và không tạo vector mới. Cả hai lệnh cập nhật theo ID và tạo lại các liên kết thuộc đồ thị `gc_graph_v3`. Các đoạn cũ ngoài danh sách nạp vẫn có thể tồn tại trong database.

**3. Kiểm tra trên Neo4j Browser.** Chạy từng truy vấn riêng trong đúng database đã cấu hình.

```cypher
MATCH (c:Chunk {pipeline:'diabetes_rag_v2'})
RETURN count(c) AS so_doan, count(c.embedding) AS so_vector
```

```cypher
MATCH (:MedicalEntity)-[r {pipeline:'gc_graph_v3'}]->(:MedicalEntity)
RETURN count(r) AS so_quan_he_y_khoa
```

Trên database mới với bộ dữ liệu hiện tại, sau khi nạp kèm vector sẽ có 51 đoạn, 51 vector và 49 quan hệ y khoa. Các quan hệ về nguồn, chủ đề và trích dẫn được tính riêng. Khởi động lại Streamlit hoặc API sau khi nạp.

**Bổ sung kiến thức thủ công.** Đọc và đối chiếu tài liệu gốc, tự viết tóm tắt tiếng Việt vào `data/curated_knowledge.json` theo một mục có sẵn. Dùng `id` riêng, giữ thông tin nguồn, URL hoặc tên tài liệu và số trang, tiêu đề, nội dung và chủ đề. Nếu bổ sung quan hệ, dùng các mã thực thể và loại quan hệ đã khai báo trong `graph.py`, đặt cột `evidence` của `graph.csv` bằng ID mục làm căn cứ. Chạy lại bước 1 trước khi nạp. Quy trình này chỉ bao phủ nội dung đã biên tập, không tự nhập toàn bộ các trang PDF.

## Tài liệu, OCR và dịch

- Kho mặc định gồm 9 mục trong [seed_knowledge.json](data/seed_knowledge.json) và 42 mục trong [curated_knowledge.json](data/curated_knowledge.json). Có 26 bản tóm lược từ PDF, trong đó có các đoạn được diễn đạt lại bằng tiếng Việt từ hai tài liệu tiếng Anh, cùng 16 mục từ web. Các tóm lược chưa được chuyên gia y tế thẩm định.
- Có thể hỏi ngắn như “Ăn táo có được không?” mà không cần nhắc lại bệnh. Chatbot phân biệt trái cây nguyên quả với nước ép. Nguồn về trái cây chỉ cung cấp kiến thức chung, chưa đánh giá được khẩu phần riêng, dị ứng hoặc tương tác thuốc.
- Câu hỏi chung như “Bị đái tháo đường nên lưu ý điều gì?” được tra theo chủ đề chăm sóc hằng ngày. Nếu hỏi cụ thể về ăn uống hoặc bàn chân, chatbot ưu tiên tài liệu của chủ đề đó. Sau khi cập nhật kho, khởi động lại Streamlit hoặc API rồi gửi lại câu hỏi để xem trích dẫn mới.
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

- [CoordinatorAgent](diabetes_app/agents/coordinator.py) điều phối kiểm tra đầu vào, BRFSS, luật, NHIS hoặc NHANES tùy chọn và phát hiện kết quả cần xem xét lại. Luồng đánh giá mặc định tra cứu tại máy. Chỉ khi bật Neo4j và đánh dấu đồng ý riêng ở bước xác nhận thì ứng dụng mới gửi các mã chủ đề tới Neo4j. Mã chủ đề cũng có thể tiết lộ mối quan tâm sức khỏe. Giải thích điểm gộp dùng 32 hoán vị Shapley so với một hồ sơ cố định (trung vị train cho model mới, hồ sơ minh họa cho model cũ). Kết quả phụ thuộc hồ sơ tham chiếu, không suy ra nguyên nhân bệnh.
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

- [ADA · Lựa chọn trái cây và tính carbohydrate trong khẩu phần](https://diabetes.org/food-nutrition/reading-food-labels/fruit)
- [CDC · Lập kế hoạch bữa ăn và so sánh trái cây nguyên quả với nước ép](https://www.cdc.gov/diabetes/healthy-eating/diabetes-meal-planning.html)
- [CDC · Chăm sóc hằng ngày khi mắc đái tháo đường](https://www.cdc.gov/diabetes/living-with/index.html)
- [NIDDK · Lập kế hoạch chăm sóc và theo dõi đái tháo đường](https://www.niddk.nih.gov/health-information/diabetes/overview/managing-diabetes)
- [NIDDK · Xét nghiệm và chẩn đoán](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis)
- [MedlinePlus • National Library of Medicine · C-peptide](https://medlineplus.gov/lab-tests/c-peptide-test/)
- [CDC · Chăm sóc bàn chân](https://www.cdc.gov/diabetes/diabetes-complications/diabetes-and-your-feet.html)
- [CDC · Nhiễm toan ceton](https://www.cdc.gov/diabetes/about/diabetic-ketoacidosis.html)
- [WHO · Đái tháo đường và biến chứng](https://www.who.int/news-room/fact-sheets/detail/diabetes)
- [NIDDK · Đái tháo đường đơn gen](https://www.niddk.nih.gov/health-information/diabetes/overview/what-is-diabetes/monogenic-neonatal-mellitus-mody)
- [NIDDK · Theo dõi glucose liên tục](https://www.niddk.nih.gov/health-information/diabetes/overview/managing-diabetes/continuous-glucose-monitoring)
- [NIDDK · Hạ đường huyết](https://www.niddk.nih.gov/health-information/diabetes/overview/preventing-problems/low-blood-glucose-hypoglycemia)

### Nguồn BRFSS và NHIS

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
