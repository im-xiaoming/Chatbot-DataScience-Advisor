# Đánh giá (Evaluation) — Lê Quang Đỉnh

## Đầu vào và đầu ra khi xử lý truy vấn

Mỗi lượt dùng câu hỏi mới và các tin nhắn gần nhất. Mục tiêu nghề nghiệp và bộ lọc do sinh viên chọn là tùy chọn. Agent chọn một `route` trước khi truy xuất.

| Câu hỏi và lịch sử | `route` | Kết quả dùng ở bước sau |
|---|---|---|
| “Môn đó cần học trước môn gì?” sau khi nhắc môn Máy học | `rag` | `query` độc lập là “Môn Máy học cần học trước môn gì?”, `topic` là `course_plan`. |
| “Môn đó cần học trước môn gì?” ở đầu hội thoại | `clarify` | Một câu hỏi làm rõ tên môn. Lượt tiếp theo dùng cùng thread để tiếp tục. |
| “Cảm ơn bạn” | `small_talk` | Câu đáp trực tiếp. |

Trong nhánh RAG, phân loại chủ đề trên câu hỏi độc lập trước khi thêm mục tiêu nghề nghiệp vào câu tìm kiếm. Bộ lọc từ giao diện tiếp tục đi cùng yêu cầu truy xuất. Trường `intent` trong sự kiện SSE `sources` biểu diễn chủ đề này.

### Quy tắc gán nhãn

| Quyết định | Ví dụ phân biệt |
|---|---|
| `rag` cho yêu cầu tra cứu học tập hoặc nghề dữ liệu, kể cả khi kho thiếu đáp án. `small_talk` cho xã giao, nhớ lại hội thoại hoặc chuyện ngoài lĩnh vực. | “Học phí Bách khoa bao nhiêu?” cần tra cứu và giữ tên trường. “Cảm ơn nhé” đáp trực tiếp. |
| `clarify` khi thiếu đối tượng và lịch sử chưa xác định được. | “Điều kiện là gì?” ở đầu hội thoại cần hỏi lại. Sau câu hỏi về học bổng thì tra điều kiện học bổng. |
| `career` cho mô tả nghề, kỹ năng, lộ trình và thu nhập của vị trí. `market` cho xu hướng, thống kê tuyển dụng, số liệu khảo sát. | “Data Engineer mới ra trường lương bao nhiêu?” thuộc career. “Theo khảo sát ITviec, lương trung vị Data Engineer bao nhiêu?” thuộc market. |
| `course_plan` cho môn cụ thể, học kỳ, tín chỉ, điều kiện học trước và chọn môn. `graduation` cho chuẩn đầu ra và điều kiện xét tốt nghiệp. | “Môn thực tập học kỳ mấy?” thuộc course_plan. “Thực tập có bắt buộc để tốt nghiệp?” thuộc graduation. |
| `general` cho học vụ, học bổng, học phí, tuyển sinh và các câu trong lĩnh vực ngoài bốn nhóm trên. | “Học kỳ 2 có những môn nào?” thuộc course_plan. “Hạn đóng học phí học kỳ 2?” thuộc general. |

Khi câu chứa nhiều dấu hiệu, gán nhãn theo thông tin sinh viên yêu cầu. Ghi lại ca bất đồng để rà bằng tay. `in_scope` trong bộ QA mô tả khả năng trả lời từ kho dữ liệu, còn `route` mô tả hành động hội thoại.

### Đo độc lập phần xử lý truy vấn

`query_cases.jsonl` bổ sung nhãn cho 148 câu đơn, 12 hội thoại và 11 ca đối chứng. Các ID cũ tham chiếu câu hỏi và lịch sử từ hai bộ QA. `must_preserve` ghi những chi tiết cần giữ, dấu `|` phân tách cách diễn đạt tương đương. `must_drop` ghi chủ đề đã bỏ khi chuyển câu hỏi.

```bash
python -m eval.run_queries --split dev
python -m eval.run_queries --split test
python -m eval.run_queries --split dev --live --ids x01 x02 x03 x04 x05 x11 f02 f03 f04 f09 k02 m02
```

Chế độ mặc định chấm chủ đề trên câu RAG độc lập. Chế độ `--live` dùng agent Ollama thật, cho retriever trả rỗng để dừng trước bước sinh câu trả lời. Dùng `--output result.json` để xem từng truy vấn, nhãn đúng và nhãn dự đoán. Chỉ số giữ chi tiết kiểm tra cụm từ, nên khi đánh giá cần đọc cả câu viết lại.

Để kiểm tra truy xuất thật sau khi dựng collection, chạy `python -m pytest -q tests/test_api.py -k clarification_resumes`. Ca kiểm thử gửi câu thiếu tên môn, tiếp tục bằng tên môn và khóa đào tạo, rồi kiểm tra nhãn chủ đề, bộ lọc tài liệu, nguồn trong top 5 và payload kiểm chứng ở sự kiện `done`. Sau khi tích hợp phần kiểm chứng, toàn bộ suite chạy với Qdrant và Ollama thật đạt 170 test và 8 subtest.

| Mốc trước khi sửa | Số câu độc lập đúng chủ đề | Macro-F1 |
|---|---:|---:|
| dev | 73/112 | 0,568 |
| test | 24/36 | 0,585 |

Sau thay đổi bộ phân loại, dev đạt 105/112 (macro-F1 0,947) và test đạt 34/36 (0,937). Trên test, một câu thị trường và một câu học vụ bị gán nhãn nghề nghiệp. Đây là kết quả trên câu độc lập trước bước viết lại của agent.

Chạy cùng các ID với Ollama `qwen3.5:4b` trước khi sửa ở `c166d4d` và sau khi tích hợp ở `46ad2d5` cho kết quả sau.

| Mẫu hội thoại | Đúng hành động | Đúng chủ đề | Giữ chi tiết truy vấn |
|---|---:|---:|---:|
| 12 ca dev | 12/12 → 12/12 | 8/9 → 9/9 | 8/9 → 9/9 |
| 11 ca test | 10/11 → 11/11 | 5/8 → 8/8 | 7/8 → 8/8 |

Để tái lập hàng test, dùng `--split test --live --ids x06 x07 x08 x09 x10 f05 f07 f08 f11 k04 m03`. Các mẫu đo trực tiếp chỉ bao gồm 23 ca đại diện từ bộ 171 ca. Ví dụ, sau khi sinh viên nhắc đang làm đơn xin chuyển ngành, “Nộp cái đó ở đâu?” đã chuyển từ hỏi lại sang truy vấn nơi nộp đơn.

Ở tập dev, 11/12 câu thị trường bị xếp sang nghề nghiệp. Trong 52 câu học vụ chung, 13 câu bị xếp sang chọn môn. Ví dụ, ngày đóng học phí có nhắc học kỳ, nhưng người hỏi cần tra thời hạn.

## Bộ câu hỏi `qa.jsonl`

148 câu: 138 câu có đáp án trong `data/normalized/`, 10 câu ngoài phạm vi (bot phải nói "chưa có thông tin"; có câu cố tình hỏi số liệu mà tài liệu không có, như lương theo TopDev).
Theo 5 chức năng của đề bài (câu trong phạm vi): Hỏi đáp ngành học 65, Vị trí công việc 27, Chọn môn theo học kỳ 21, Thị trường tuyển dụng 14, Yêu cầu đầu ra 11. 48/49 tài liệu có câu hỏi; báo cáo TopDev chỉ có mục lục, không có số liệu, nên dùng làm câu ngoài phạm vi (o06).
Bản đầu (23/11) có 60 câu (id c01–c10, k01–k09, m01–m05, g01–g07, r01–r08, n01–n03, a01–a03, s01–s04, t01–t06, o01–o05); bản 24/11 thêm 88 câu. Muốn so với kết quả cũ thì chạy `--only` với các id bản đầu.
`qa_followup.jsonl`: 12 đoạn hội thoại hỏi nối tiếp.

Mỗi dòng:

| Trường | Ý nghĩa |
|---|---|
| `id` | c = chọn môn, k = nghề nghiệp, m = thị trường, g = tốt nghiệp, r/n/a/s/t = quy chế, ngành, thông báo, học bổng, hỗ trợ SV, o = ngoài phạm vi |
| `function` | 1 trong 5 chức năng của đề bài |
| `goal` | Mục tiêu nghề nghiệp gửi kèm (nếu có) |
| `gold_urls` | `url` trong front-matter của tài liệu chứa đáp án (không dùng `chunk_id` vì đổi khi chỉnh cách chia chunk) |
| `answer` | Đáp án mẫu, viết lại từ tài liệu |
| `key_facts` | Ý bắt buộc phải có trong câu trả lời; `"a\|b"` = chấp nhận một trong các cách viết |
| `in_scope` | `false` với câu ngoài dữ liệu |

Mọi `gold_urls` và `key_facts` đã được kiểm tra là có thật trong tài liệu gốc (`tests/test_eval_common.py` kiểm tra định dạng).
Thêm câu mới: giữ đúng định dạng trên, đọc tài liệu gốc trước khi viết đáp án.

## Cách chạy

```bash
# 1. Tìm kiếm: so sánh các cách tìm (giả = từ khoá, làm mốc)
uv run python -m eval.run_retrieval
uv run python -m eval.run_retrieval --mode qdrant --strategies dense,sparse,hybrid --rerank   # khi Qdrant có dữ liệu

# 0. Kiểm tra máy trước (Ollama, model, Qdrant, Postgres) và lấy lệnh chạy gợi ý
uv run python -m api.doctor

# 2. Câu trả lời: chạy cả pipeline, chấm tự động
uv run python -m eval.run_answers                          # tìm kiếm giả + Ollama
uv run python -m eval.run_answers --qa eval/qa_followup.jsonl   # 6 đoạn hội thoại hỏi nối tiếp
uv run python -m eval.run_answers --retriever qdrant --judge
uv run python -m eval.run_answers --llm fake --limit 5     # thử nhanh

# 3. Gộp kết quả thành bảng Markdown cho báo cáo
uv run python -m eval.report      # -> eval/results.md
```

Kết quả chi tiết từng câu nằm ở `eval/out/answers-*.jsonl` (câu trả lời, nguồn, ý còn thiếu, thời gian).

## Chỉ số

| Chỉ số | Cách tính |
|---|---|
| Hit@k, Recall@k, MRR | Theo `url` tài liệu, sau khi gộp các chunk cùng tài liệu |
| Ý bắt buộc có trong câu trả lời | Tỉ lệ `key_facts` xuất hiện (không phân biệt hoa thường) |
| Tài liệu đúng có trong ngữ cảnh | Ít nhất 1 `gold_url` nằm trong các chunk đưa cho LLM |
| Có ghi nguồn / Trích dẫn sai số | Câu trả lời có `[n]`; số `[n]` vượt quá số nguồn |
| Mã môn bịa / Môn ghi sai học kỳ | Mã 7 chữ số không có trong niên giám 2023; dòng ghi 1 mã môn + 1 học kỳ khác niên giám (`rag/generation/course_check.py`) |
| Viết lại câu hỏi nối tiếp đúng | Bộ `qa_followup.jsonl`: câu viết lại chứa đủ `expected_query` |
| Từ chối câu ngoài phạm vi | Câu trả lời có cụm "chưa có thông tin", "không tìm thấy"... |
| Bám ngữ cảnh, Đúng so với đáp án | LLM giám khảo chấm 1–5 (`--judge`); nên chấm tay 10 câu để kiểm tra giám khảo |

## Kết quả mốc (23/11/2026, tìm kiếm giả theo từ khoá)

Hit@5 = 85%, MRR = 0,64 trên 55 câu. Câu trượt: k08, m03, m04 (tài liệu tiếng Anh: O*NET, WEF — tìm theo từ khoá tiếng Việt không khớp, cần dense embedding), g07, r06, a02, t03, t06.
Lấy 8 chunk thay vì 6 tăng tỉ lệ có tài liệu đúng trong ngữ cảnh từ 76% lên 84%, nên `TOP_K` mặc định là 8.
