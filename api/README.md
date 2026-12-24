# API chatbot tư vấn lộ trình KHDL — hướng dẫn chạy

API FastAPI (`api/main.py`) stream câu trả lời từng token bằng SSE, kèm giao diện web trong `frontend/`
(mở `http://localhost:8000`). Có đăng ký/đăng nhập và lưu lịch sử trò chuyện (`api/auth.py`, SQLite `data/app.db`).
Mọi lệnh chạy từ thư mục gốc repo.

## API gợi ý lộ trình

`POST /api/v1/recommendations/study-plan` nhận `program_id` (trường `doc_id` của
bảng chương trình gốc trong `data/structured/`) và hồ sơ gồm mã môn đã hoàn thành,
học kỳ hiện tại, mục tiêu nghề nghiệp, giới hạn tín chỉ. Response gồm môn gợi ý,
mã/tên/học kỳ/tín chỉ/loại môn, lý do, điều kiện chưa đạt, cảnh báo và nguồn.

Endpoint dùng `CurriculumRecommendationEngine` và đọc môn từ
`data/structured/*.json`. Backend kiểm tra môn đã hoàn thành, tiên quyết/học trước,
song hành, nhóm tự chọn và giới hạn tín chỉ. Sau đó Ollama xếp hạng các môn tự
chọn hợp lệ theo mục tiêu nghề nghiệp và ưu tiên sinh viên, rồi tạo phần tóm tắt.
Backend giữ nguyên môn bắt buộc và xác nhận mọi mã môn, tín chỉ, học kỳ cùng ràng
buộc; AI không được phép thêm môn ngoài chương trình. Response có `ai_used` để
giao diện phân biệt kết quả AI với phương án dự phòng theo quy tắc.

Nguồn nghề nghiệp nằm trong `data/normalized/career_role/`. Engine dùng bảng liên
hệ môn–kỹ năng nghề khi cả mã và tên môn khớp; các liên hệ này có thể áp dụng cho
học kỳ ở khóa khác nếu môn vẫn trùng. Nếu kỳ đang xét chưa có môn tự chọn được ánh
xạ cho nghề, engine không gắn nhãn phù hợp chỉ dựa trên suy đoán từ tên môn. Nếu
sinh viên nhập ưu tiên khớp tên một môn, AI có thể xếp hạng theo ưu tiên đó. Khi
mô hình không trả kết quả hợp lệ hoặc chưa được kết nối, API trả danh sách hợp lệ
theo quy tắc chương trình và ghi cảnh báo.

Dataset đánh giá recommendation nằm ở `eval/datasets/recommendation_api.jsonl`. Tạo lại bằng
`uv run python -m eval.datasets.build_recommendation`; các mã môn và kỳ học được
đọc trực tiếp từ `data/structured/*.json`. Mỗi ca dùng các môn bắt buộc ở những
học kỳ trước làm hồ sơ đã hoàn thành, rồi đối chiếu môn bắt buộc của học kỳ đang
xét; môn tự chọn không bị ép thành một đáp án duy nhất.

## 1. Chạy với Qdrant và Ollama

Xem [hướng dẫn chạy trên Windows](../README.md#chạy-cục-bộ-trên-windows) để khởi động Docker, lập chỉ mục collection `QQ` và chạy giao diện bằng Git Bash. API mặc định dùng `embeddinggemma-2:latest` (768 chiều) cho truy xuất và `qwen3.5:4b` cho câu trả lời. Khi chỉ chạy API trên collection có sẵn, dịch vụ cần Qdrant và Ollama; model embedding phải khớp kích thước vector của collection.

```bash
uv run uvicorn api.main:app
```

Mở `http://localhost:8000`, đăng ký một tài khoản rồi hỏi thử. Muốn bỏ bước đăng nhập thì đặt `AUTH_REQUIRED=0`.

Xem lưu ý về pipeline trong hướng dẫn trên nếu cần lập chỉ mục từ đầu.

## 2. Biến môi trường

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `MCP_CONFIG` | `mcp.json` | MCP servers the agent may call (`agent/mcp_gateway.py`). With `google-search` configured the agent gets a `search_web` tool for on-topic questions the documents cannot answer. Missing file: no web search. |
| `ADMIN_USERS` | (empty) | Comma-separated usernames allowed into the `/admin` pages. Empty means nobody. |
| `RERANK` | `0` | `1`: lấy 2 × TOP_K chunk rồi sắp xếp lại bằng cross-encoder `BAAI/bge-reranker-v2-m3` (lần đầu tải model khoảng 2 GB). |
| `TOP_K` | `8` | Số chunk đưa vào ngữ cảnh. Đo trên eval: k=8 đủ ý hơn k=6 nhưng chậm hơn (xem chú thích trong `api/main.py`). |
| `NUM_CTX` | `8192` | Cửa sổ ngữ cảnh gửi Ollama. Mặc định 32.768 của loader làm Ollama hết RAM trên máy 16 GB. |
| `CHAT_MAX_OUTPUT_TOKENS` | `512` | Giới hạn độ dài câu trả lời RAG do Ollama sinh để giảm thời gian tạo nội dung dài. |
| `EMBED_CPU` | `1` | `1`: nhúng câu hỏi trên CPU để Ollama giữ được cả 2 model trong GPU 4 GB (tránh dỡ/nạp model mỗi câu). `0`: theo config của nhóm. |
| `AUTH_REQUIRED` | `1` | `0`: người chưa đăng nhập vẫn chat được; hội thoại của họ không được lưu (trình duyệt tự gửi lịch sử). Người đã đăng nhập vẫn được lưu như thường. |
| `DATABASE_URL` | `data/app.db` | Postgres lưu người dùng, hội thoại, hồ sơ (bảng SQLAlchemy ở `agent/memory/store.py`, `api/auth.py`, tự tạo khi khởi động). Đường dẫn file = SQLite. |
| `APP_DB` | (trống) | Ghi đè `DATABASE_URL`; đường dẫn file hoặc `:memory:` = SQLite (test, demo nhanh). |
| `AUTH_SECRET` | (tự sinh) | Khoá ký token. Bỏ trống thì tự sinh một lần và lưu trong bảng `meta`. |
| `TOKEN_DAYS` | `7` | Số ngày token đăng nhập còn hạn. |

PowerShell đặt biến cho phiên hiện tại bằng `$env:TÊN="giá trị";` trước lệnh chạy.

## 3. Đánh giá

Chi tiết bộ câu hỏi và cách đọc chỉ số: `eval/README.md`. Kết quả ghi vào `eval/out/`.

```bash
uv run python -m eval.retrieval.run --strategies dense,sparse,hybrid   # thêm --rerank để so cả bản rerank
uv run python -m eval.answers.run --retriever qdrant --judge                         # 148 câu, khoảng 2 giờ trên máy 4 GB VRAM
uv run python -m eval.answers.run --retriever qdrant --qa eval/datasets/qa_followup.jsonl     # 12 hội thoại nối tiếp
uv run python -m eval.answers.run --retriever qdrant --only c01,k02                  # chỉ chạy vài câu khi sửa prompt
uv run python -m eval.answers.run --qa eval/datasets/qa_generated.jsonl                          # 67 câu sinh từ data/normalized (eval.datasets.build_qa)
uv run python -m eval.answers.rescore eval/out/answers-qdrant-ollama.jsonl                   # chấm lại sau khi sửa cách chấm, không gọi LLM
```

PowerShell dùng đúng các lệnh trên.

Lưu ý: `uv run python -m eval.report` gộp các file trong `eval/out/` (không đọc thư mục con) và **ghi đè toàn bộ
`eval/results.md`**, kể cả phần viết tay (so sánh v148/final148). Sao lưu file đó trước khi chạy.
