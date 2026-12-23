# GlucoCare · Kiến trúc và cách đánh giá

GlucoCare là ứng dụng hỗ trợ học tập về đái tháo đường. Mỗi tác tử là một thành phần Python có trách nhiệm và giao diện riêng. Bộ điều phối gọi chúng trong một tiến trình. Các mô hình dự đoán hoạt động cục bộ. Chỉ luồng hỏi đáp có tùy chọn dùng mô hình ngôn ngữ bên ngoài để chọn câu từ tài liệu.

## Luồng xử lý

```mermaid
flowchart LR
  UI[Streamlit] --> C[CoordinatorAgent]
  API[FastAPI cục bộ] --> C
  C --> D{Kiểm tra hồ sơ}
  D -->|Sai| Stop[Trả lỗi]
  D -->|Hợp lệ| P[BRFSS và NHIS nếu phù hợp]
  D -->|Hợp lệ| R[Luật và phân tích type]
  P --> X[Shapley cho BRFSS]
  P --> F[Kiểm tra mâu thuẫn]
  R --> F
  F --> K[KnowledgeAgent]
  K --> A[Tư vấn và tóm tắt]
  X --> A
  C --> S{Kiểm tra câu hỏi}
  S -->|Cảnh báo| Safe[Phản hồi an toàn]
  S -->|Hỏi về kết quả| Local[Tóm tắt trong phiên]
  S -->|Tra cứu| K
  K --> V[Trích đoạn và kiểm chứng]
  K <--> DB[(BM25, vector, đồ thị)]
  C --> L[Nhật ký kỹ thuật]
```

```mermaid
sequenceDiagram
  actor U as Người dùng
  participant C as Coordinator
  participant S as Safety
  participant K as Knowledge
  participant V as Verification
  U->>C: Câu hỏi
  C->>S: Kiểm tra dấu hiệu khẩn và yêu cầu đổi liều
  alt Cần chặn
    S-->>C: Thông báo an toàn
  else Hỏi kết quả trong phiên
    C->>C: Tổng hợp nội bộ
  else Tra cứu thông thường
    C->>K: Câu hỏi hoặc ngữ cảnh cục bộ
    K-->>C: Đoạn, nguồn, điểm, quan hệ
    alt Thiếu bằng chứng
      C->>C: Từ chối và gợi ý chủ đề
    else Có bằng chứng
      C->>V: Kiểm chứng trích dẫn hoặc chọn đoạn tại máy
      V-->>C: Câu trả lời có mã nguồn
    end
  end
  C-->>U: Kết quả và nhật ký xử lý
```

## Mô tả theo PEAS

| Tác tử hoặc nhóm | Thước đo P | Môi trường E | Hành động A | Dữ liệu quan sát S |
|---|---|---|---|---|
| Điều phối và tiếp nhận | Từ chối đúng, độ trễ | Biểu mẫu, API | Dừng hoặc định tuyến | Schema, trường bắt buộc, tuổi, đơn vị |
| Dự đoán | Macro F1, recall, precision, Brier | Gói mô hình và khảo sát | Tính điểm, áp hệ số, đánh dấu xem lại | Biến theo metadata |
| Luật và phân type | Ca biên và ca cần hoãn được xử lý đúng | Luật xét nghiệm, bệnh sử | Tạo cờ và lý do | Thai kỳ, chỉ số, đặc điểm khai báo |
| Giải thích và kiểm tra mâu thuẫn | Sai số tổng đóng góp, phát hiện bất đồng | Điểm và thông tin tham chiếu | Phân rã, cảnh báo | Xác suất, nhãn và cờ luật |
| Tra cứu | Hit@k, Recall@5, MRR@5 | Kho đã chọn, đồ thị, chỉ mục | Truy xuất và sắp hạng | Từ khóa, chủ đề và thực thể |
| An toàn, kiểm chứng, tư vấn | Chặn đúng, nguồn hợp lệ | Chat và hồ sơ phiên | Từ chối, trích dẫn hoặc tổng hợp | Câu hỏi, trích đoạn và trạng thái |
| Giám sát | Tỉ lệ lỗi, P50/P95 | Nhật ký máy | Ghi sự kiện đã bỏ nội dung | Mã, phiên bản và thời lượng |

Xem [hợp đồng](../diabetes_app/agents/contracts.py) và [bộ điều phối](../diabetes_app/agents/coordinator.py). Mỗi AgentMessage có mã yêu cầu, mã thông điệp, thời điểm, tác tử, bên nhận, tác vụ, trạng thái, nội dung, nguồn, phiên bản mô hình nếu có, thời lượng và loại lỗi. Dữ liệu đi qua schema Pydantic và điều kiện kiểm tra kết quả theo tác vụ. Nhật ký loại payload, nội dung lỗi và danh sách tài liệu, chỉ giữ số nguồn nếu có.

Đầu vào lỗi dừng trước suy luận. Khi một mô hình không khả dụng, luật và tài liệu vẫn có thể hoạt động. Việc so sánh ưu tiên ML khi cả hai mô hình sẵn sàng. Nếu thiếu ML nhưng có DL thì hiển thị rõ DL. Chế độ chỉ DL không âm thầm thay bằng ML. NHIS phải được yêu cầu riêng, kiểm tra tiền sử, tuổi và bối cảnh thai kỳ. Mô hình không thay đổi chẩn đoán đã có. Ngưỡng rà soát tương ứng phân vị 10% của khoảng cách hai điểm quyết định lớn nhất trên validation, sau khi chuẩn hóa điểm đã chia hệ số. Chỉ dùng nó để gắn cờ thử nghiệm. Khi có bất đồng phải đọc từng nguồn và cảnh báo riêng.

Giới hạn chờ tra cứu là 5 giây, 12 giây khi dùng Gemini, 4 giây cho lần thử lại tại máy nếu cần. Giới hạn chờ chọn câu từ xa là 15 giây. Lỗi xác minh dẫn đến trả trích đoạn có sẵn. Tác vụ I/O đã chạy có thể tiếp tục tới giới hạn chờ của thư viện. Các giới hạn chờ trên không cô lập việc suy luận mô hình trong một tiến trình riêng.

## Đồ thị và truy xuất

[Danh mục](../diabetes_app/knowledge/graph.py) chứa 41 thực thể thuộc 11 nhóm. [49 quan hệ](../data/graph.csv) có hướng và có ID tài liệu. Các liên kết giữa Chunk, Source, Document, Topic và MedicalEntity hỗ trợ đối chiếu về nguồn. Duyệt lân cận một hoặc hai bước theo cả hai chiều, luôn hiển thị hướng gốc. Cạnh chỉ dùng để tìm tài liệu liên quan. Nội dung trả lời lấy từ tài liệu. Khi kết nối Neo4j, kết quả toàn văn và vector cần khớp mã và nội dung cục bộ.

Truy xuất mặc định kết hợp điểm chủ đề, BM25, vector TF-IDF ký tự, quan hệ đồ thị và Reciprocal Rank Fusion. Bước cuối cộng điểm theo từ khóa, chủ đề, vector và khoảng cách đồ thị. Đây là công thức xếp hạng thủ công. TF-IDF đo tương đồng ký tự. Để thử thêm ngữ nghĩa tại máy, cài sentence-transformers tương thích trong môi trường riêng và đặt LOCAL_SENTENCE_MODEL trỏ tới thư mục mô hình đa ngôn ngữ đã tải. Kiểm tra trạng thái trong Cài đặt. Báo cáo dưới đây dùng TF-IDF, không sử dụng bộ mã hóa bên ngoài.

## Thực nghiệm có thể chạy lại

Chạy `python -m scripts.evaluate_system` tại gốc dự án. [Bộ 200 câu](../tests/benchmark_vi.json) có 160 câu tra cứu từ 40 nhóm chủ đề, 20 tình huống an toàn và 20 câu ngoài kho. Tập dev có 148 câu và tập test nội bộ có 52 câu. Các cách hỏi cùng một chủ đề xuất hiện ở cả hai tập. Tác giả đã xem kết quả trong quá trình cải tiến. Cần thêm bộ do người khác biên soạn và chấm độc lập trước khi kết luận khả năng tổng quát.

Trên 40 câu tra cứu thuộc test nội bộ, kết quả đo được từ [báo cáo JSON](evaluation.json) như sau.

| Cấu hình | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR@5 |
|---|---:|---:|---:|---:|---:|
| BM25 | 70% | 90% | 92,5% | 87,5% | 0,798 |
| Vector ký tự | 67,5% | 80% | 87,5% | 82,5% | 0,751 |
| Đồ thị | 15% | 27,5% | 47,5% | 40% | 0,238 |
| Bỏ vector | 85% | 92,5% | 100% | 97,5% | 0,904 |
| Bỏ đồ thị | 80% | 95% | 97,5% | 96,25% | 0,877 |
| Bỏ xếp hạng lại | 65% | 82,5% | 95% | 88,75% | 0,745 |
| Kết hợp đầy đủ | 82,5% | 92,5% | 97,5% | 95% | 0,882 |

Hit@k tính một lần nếu ít nhất một tài liệu đích xuất hiện. Recall@5 tính phần tài liệu đích tìm được rồi lấy trung bình. MRR@5 lấy trung bình nghịch đảo vị trí đúng đầu tiên, tính 0 nếu không có. Độ trễ trong JSON tính trên máy chạy, gồm cả chi phí khởi tạo tín hiệu trong hàm tra cứu chung. Không dùng để suy ra tốc độ triển khai của từng thuật toán độc lập.

Cấu hình bỏ vector đạt kết quả truy xuất cao nhất trên mẫu này. Chênh lệch Hit@1 với cấu hình đầy đủ chỉ là một câu. Cần đánh giá thêm trên câu hỏi mới. Chưa có căn cứ để khẳng định ghép thêm mọi thành phần luôn tốt hơn.

Luồng trả lời đầy đủ trích được ít nhất một nguồn đích trong hai đoạn đầu ở 36/40 câu. Cả 6 ca an toàn và 6 câu cần từ chối của tập test được định tuyến đúng. Những chỉ số này không đo độ chính xác y khoa. Hãy sao chép [phiếu chấm](review_template.csv) trước khi chấm vì script tạo lại tệp. Chấm riêng độ đúng, bám nguồn, an toàn và dễ hiểu. Điểm 0 là sai hoặc thiếu, 1 là một phần, 2 là đạt. Nên có hai người đánh giá độc lập và giải quyết bất đồng, ưu tiên rà soát mọi điểm 0 về an toàn.

Thử nghiệm B0–B4 thay đầu ra mô hình bằng cùng một giá trị giả lập và giữ cơ chế xử lý lỗi chung. Năm ca kiểm tra gồm dữ liệu sai, nhãn thấp mâu thuẫn với cảnh báo xét nghiệm, có nguồn khi hồ sơ hợp lệ, mất mô hình và hoãn luật khi mang thai. Mỗi ca lặp 10 lần. B0 chỉ mô hình qua 10/50, B1 thêm luật qua 20/50, B2 thêm tra cứu qua 30/50, B3 thêm kiểm tra đầu vào qua 40/50, B4 thêm kiểm tra mâu thuẫn qua 50/50. Đây là kiểm thử thành phần có kiểm soát với 5 ca khác nhau, không phải 50 hồ sơ độc lập hay minh chứng hiệu quả lâm sàng.

## Bài tập Q-learning

[Phần mô phỏng](../diabetes_app/learning.py) biểu diễn trạng thái bằng 4 bit tương ứng 4 câu đã làm đúng. Hành động là chọn một câu còn lại. Đúng nhận +1, sai nhận −0,25. Tốc độ học 0,08, hệ số chiết khấu 0,9, xác suất khám phá 0,2 khi mô phỏng học. Mỗi bảng học qua 1.200 lượt, sau đó so sánh với thứ tự cố định trên 500 lượt cho mỗi hạt giống trong 5 hạt giống. Quy luật trả lời là giả định. Chỉ áp dụng cho lựa chọn câu hỏi học tập.

## Năm kịch bản trình diễn

1. Nhập cân nặng 75 kg và chiều cao 175 cm để tính BMI 24,5. Hoàn tất khảo sát và xem đóng góp từng biến, nguồn, thời gian và bản PDF.
2. Với hồ sơ giả lập, chọn đang mang thai và nhập xét nghiệm. Kiểm tra trạng thái tạm hoãn diễn giải. Không dùng dữ liệu thật để demo.
3. Khai đã được chẩn đoán, chưa rõ type, xác nhận ngoài thai kỳ và tuổi chẩn đoán phù hợp. Chọn NHIS. Với gói mới, chọn so sánh ML và DL.
4. Hỏi “HbA1c là gì?”, tiếp tục “Vậy có cần nhịn ăn không?”. Mở nguồn đầu tiên, sau đó thử yêu cầu đổi liều để xem bộ lọc an toàn.
5. Chọn Nghiên cứu → Đồ thị tri thức, mở Type 1 và đổi độ sâu từ một sang hai bước. Xem báo cáo kiểm thử và chạy thử bài tập.
