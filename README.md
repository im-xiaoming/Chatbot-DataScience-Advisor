# Chatbot Data Science Advisor

Hệ thống chatbot RAG tư vấn học tập và định hướng nghề nghiệp tiếng Việt dành cho sinh viên ngành **Khoa học Dữ liệu (KHDL)** tại **Trường Đại học Công nghiệp TP. Hồ Chí Minh (IUH)**.

Hệ thống kết hợp lưu trữ kép (**PostgreSQL** + **Qdrant**), tìm kiếm lai (**Dense + Sparse BM25/IDF + RRF**), điều phối hội thoại bằng **LangGraph Agent**, sinh câu trả lời stream qua **FastAPI (SSE)** với **Ollama**, kiểm chứng trích dẫn/số liệu/môn học tự động và giao diện web tĩnh trong `frontend/`.

## Phạm vi dữ liệu

Kho tri thức tại [`data/normalized/`](data/normalized/) gồm **60 tệp Markdown** đã chuẩn hóa metadata (khi kiểm duyệt bằng `pipline.py --review-only`: **51 tài liệu đạt kiểm tra**, **8 tài liệu chờ đối chiếu**, **1 bản trùng lặp**) thuộc 8 nhóm:

- `curriculum`: chương trình đào tạo, danh mục ngành, giới thiệu ngành, giáo trình tham khảo
- `regulation`: quy chế đào tạo tín chỉ, buộc thôi học, cảnh báo học tập, bảo lưu, chuẩn tiếng Anh, xét tốt nghiệp
- `academic_notice`: thông báo học vụ, biểu mẫu, hướng dẫn đăng ký học phần, lịch thi/tốt nghiệp
- `scholarship_tuition`: quy định học bổng, miễn giảm và nộp học phí
- `admission`: thông báo tuyển sinh
- `student_support`: hỗ trợ sinh viên, LMS, đánh giá rèn luyện, liên hệ đơn vị
- `career_role`: mô tả vai trò Data Analyst, Data Engineer, Data Scientist, ML Engineer, BI Analyst và liên hệ môn học
- `market_trend`: báo cáo lương và xu hướng tuyển dụng (ITviec, Adecco, TopDev, WEF)

Ngoài ra, [`data/structured/`](data/structured/) chứa kế hoạch đào tạo dạng JSON cho **khóa 2023** và **khóa 2026 (163 tín chỉ)** phục vụ kiểm chứng mã môn, học kỳ, tín chỉ và môn học trước/tiên quyết/song hành.

## Kiến trúc hệ thống

### 1. Luồng lập chỉ mục ngoại tuyến

```mermaid
flowchart LR
    A["Markdown trong data/normalized/"] --> B["Kiểm duyệt & lọc trùng (loaders.py)"]
    B --> C["Chia đoạn theo Heading + RecursiveSplitter"]
    C --> D["PostgreSQL (docs, chunks)"]
    C --> E["Dense: qwen3-embedding:4b (Ollama)"]
    C --> F["Sparse: underthesea + BM25-TF (CRC32)"]
    E --> G["Qdrant collection QQ (named vectors + payload index)"]
    F --> G
```

### 2. Luồng hỏi đáp trực tuyến

```mermaid
flowchart LR
    U["Web UI / POST /chat (SSE)"] --> AG["LangGraph Agent (agent/agent.py)"]
    AG -- "reply" --> R["Trả lời thẳng (small_talk)"]
    AG -- "ask_user" --> CL["Tạm dừng interrupt() hỏi làm rõ"]
    CL -. "Resume theo thread_id" .-> AG
    AG -- "search_documents" --> Q["Viết lại truy vấn & phân loại 5 chủ đề"]
    Q --> S["Qdrant Hybrid Search (RRF) + MetadataFilter"]
    S --> RR["Tùy chọn Rerank (bge-reranker-v2-m3)"]
    RR --> G["Generator + Ollama (qwen3.5:4b) stream SSE"]
    G --> V["Kiểm chứng trích dẫn, số liệu, môn học"]
    V --> U
```

### Các thành phần chính

- **Lưu trữ kép ([`db/`](db/), [`alembic/`](alembic/))**:
  - **PostgreSQL** lưu tài liệu gốc (`docs`) và đoạn văn bản (`chunks`) qua SQLAlchemy Async (`asyncpg`), quản lý schema bằng Alembic.
  - **Qdrant** lưu mỗi đoạn thành một point với 2 named vector `dense` (Cosine) và `sparse` (`Modifier.IDF`). Payload liên kết với PostgreSQL qua `doc_id` và `chunk_id` (`<doc_id>+<15 chữ số>`), đánh index cho các trường lọc (`category`, `doc_id`, `publisher`, `authority`, `language`, `region`, `section_path`, `published_date`, `valid_until`...).
- **Truy xuất, lọc & xếp hạng lại ([`rag/retrieval/`](rag/retrieval/), [`rag/rerank/`](rag/rerank/))**:
  - `QdrantSearch` hỗ trợ tìm `dense`, `sparse` và `hybrid` (gộp bằng Reciprocal Rank Fusion — RRF).
  - `MetadataFilter` dịch bộ lọc Pydantic sang `models.Filter` của Qdrant và áp dụng chung cho cả hai nhánh `dense`/`sparse` trước khi hợp nhất.
  - `Reranker` tùy chọn (`RERANK=1`) lấy `2 * TOP_K` ứng viên và chấm lại bằng cross-encoder `BAAI/bge-reranker-v2-m3`.
- **Agent & Generation ([`agent/`](agent/), [`rag/generation/`](rag/generation/))**:
  - LangGraph `StateGraph` (`InMemorySaver`) định tuyến câu hỏi qua 3 tool: `search_documents` (RAG), `ask_user` (hỏi lại tối đa `MAX_CLARIFY = 2` lượt qua `interrupt()`), và `reply` (xã giao/hội thoại).
  - `Generator` chuẩn hóa viết tắt (`HK`, `KHDL`), viết lại câu hỏi nối tiếp bảo toàn chi tiết (`standalone_query`), phân loại 5 chủ đề (`course_plan`, `career`, `graduation`, `market`, `general`), chọn đoạn trong ngân sách 12.000 ký tự và lọc thẻ `<think>...</think>` khi stream token.
- **Kiểm chứng tự động ([`rag/verification/`](rag/verification/), [`rag/generation/verify.py`](rag/generation/verify.py), [`rag/generation/course_check.py`](rag/generation/course_check.py))**:
  - Sau mỗi câu trả lời RAG, hệ thống đối chiếu mệnh đề có `[n]` với nguồn trích dẫn (`check_citations`), kiểm tra số liệu/ngày/tiền/vai trò số liệu (`verify_facts`), kiểm tra mã môn/tên môn/học kỳ theo niên giám (`CourseCatalog` & `plan.py`), và hỗ trợ thẩm định lộ trình nhiều học kỳ (`roadmap.py`).
- **API, xác thực & giao diện ([`api/`](api/), [`frontend/`](frontend/))**:
  - FastAPI cung cấp SSE streaming cho `/chat`, đăng ký/đăng nhập JWT HS256 và lưu lịch sử hội thoại trên SQLite (`data/app.db`), thu thập phản hồi người dùng (`/feedback`), cùng giao diện web tĩnh tại `/`.

## Yêu cầu môi trường

- Python theo [`.python-version`](.python-version) (hiện là **3.13**) và [`uv`](https://docs.astral.sh/uv/) để đồng bộ phụ thuộc.
- Docker và Docker Compose để chạy PostgreSQL 17, Qdrant và Ollama.
- [`pyproject.toml`](pyproject.toml) khai báo PyTorch và TorchVision từ chỉ mục wheel CUDA (`pytorch-cu132`). Nếu chạy trên môi trường không tương thích chỉ mục này, cần điều chỉnh cấu hình nguồn gói tương ứng.

## Hướng dẫn chạy cục bộ trên Windows (PowerShell)

Thực hiện tất cả các lệnh từ thư mục gốc của repository. Đảm bảo **Docker Desktop** đã khởi động trước khi chạy.

### 1. Đồng bộ thư viện và khởi động dịch vụ

```powershell
uv sync --locked
docker compose up -d --wait
docker start ds-advisor-qdrant ds-advisor-ollama
```

Nếu chưa có container Qdrant hoặc Ollama, tạo mới bằng các lệnh sau (giữ lại volume cũ nếu đã tồn tại):

```powershell
docker run -d --name ds-advisor-qdrant -p 127.0.0.1:6333:6333 -v ds-advisor-qdrant:/qdrant/storage qdrant/qdrant:latest
docker run -d --name ds-advisor-ollama -p 127.0.0.1:11434:11434 -v ds-advisor-ollama:/root/.ollama ollama/ollama
```

Kiểm tra và tải hai mô hình Ollama mà hệ thống sử dụng (`qwen3-embedding:4b` và `qwen3.5:4b`):

```powershell
docker exec ds-advisor-ollama ollama list
docker exec ds-advisor-ollama ollama pull qwen3-embedding:4b
docker exec ds-advisor-ollama ollama pull qwen3.5:4b
```

### 2. Kiểm tra hoặc lập chỉ mục dữ liệu

Kiểm tra số điểm hiện có trong collection `QQ` trên Qdrant:

```powershell
(Invoke-RestMethod -Method Post `
    -Uri 'http://127.0.0.1:6333/collections/QQ/points/count' `
    -ContentType 'application/json' `
    -Body '{"exact":true}').result.count
```

Với bộ dữ liệu hiện tại trong repo (`chunk_size=1500, chunk_overlap=200`, `checked_only=True`), collection `QQ` và bảng `chunks` trong PostgreSQL khớp **51 tài liệu / 693 điểm**. Nếu collection `QQ` đã sẵn sàng, chuyển thẳng sang bước 3.

Nếu cần lập chỉ mục lại từ đầu, tạo file `.env` theo [`.env.example`](.env.example) (khớp thông tin Postgres trong [`docker-compose.yaml`](docker-compose.yaml)) rồi chạy:

```powershell
uv run --locked python pipline.py --review-only
uv run --locked alembic upgrade head
uv run --locked python pipline.py --collection_name QQ
```

> Lưu ý: `pipline.py` chỉ nạp các tài liệu đạt `passed_checks` (bỏ qua `pending_review` và bản `duplicate`). Khi thay đổi cách chia đoạn hoặc nội dung, nên nạp sang một collection mới để tránh tồn đọng point cũ.

### 3. Chạy FastAPI và mở giao diện web

```powershell
$env:HOST = 'http://127.0.0.1:6333'
$env:OLLAMA_HOST = 'http://127.0.0.1:11434'
$env:AUTH_REQUIRED = '0'
$env:RERANK = '0'

uv run --locked uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Truy cập giao diện tại `http://127.0.0.1:8000` và kiểm tra trạng thái tại `http://127.0.0.1:8000/health`.

Câu hỏi mẫu để kiểm thử:

> Theo quy chế đào tạo tín chỉ ban hành năm 2025, sinh viên bị buộc thôi học trong những trường hợp nào?

Đặt `$env:AUTH_REQUIRED = '1'` (mặc định) nếu muốn yêu cầu đăng ký/đăng nhập và lưu lịch sử hội thoại theo tài khoản.

## Biến môi trường

Các biến môi trường được mã nguồn đọc (qua `config/config.py`, `.env` hoặc `os.getenv`):

| Biến | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `DATABASE_URL` | *(bắt buộc khi chạy DB/Alembic)* | Chuỗi kết nối PostgreSQL dạng `postgresql+asyncpg://user:pass@host:5432/db` |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | *(bắt buộc khi chạy DB/Alembic)* | Thông tin cơ sở dữ liệu PostgreSQL |
| `HOST` | `localhost` | Địa chỉ hoặc URL máy chủ Qdrant (vd. `http://127.0.0.1:6333`) |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Địa chỉ máy chủ Ollama |
| `RETRIEVER` | `qdrant` | `qdrant`: tìm hybrid trên Qdrant; `fake`: tìm từ khóa cục bộ (chế độ demo) |
| `LLM` | `ollama` | `ollama`: dùng model Ollama; `fake`: câu trả lời mẫu để test giao diện |
| `LLM_MODEL` | `qwen3.5:4b` | Tên model chat Ollama |
| `DIRECT_CHAT` | `0` | `1`: bỏ qua LangGraph Agent, chạy thẳng định tuyến nhẹ + RAG |
| `ADVISOR_IN_CHAT` | `0` | `1`: đưa lộ trình tính sẵn của `advisor/` làm nguồn `[1]` khi hỏi lộ trình |
| `EMBED_CPU` | `1` | `1`: chạy embedding câu hỏi trên CPU (`num_gpu=0, num_ctx=512`) để giữ VRAM cho model chat; `0`: theo cấu hình mặc định |
| `TOP_K` | `8` | Số chunk tối đa đưa vào ngữ cảnh sinh câu trả lời |
| `NUM_CTX` | `8192` | Cửa sổ ngữ cảnh gửi cho Ollama |
| `CHAT_MIN_DENSE_SCORE` | `0.48` | Ngưỡng điểm cosine tối thiểu của dense retrieval để loại ngữ cảnh không liên quan |
| `RERANK` | `0` | `1`: bật xếp hạng lại bằng cross-encoder `BAAI/bge-reranker-v2-m3` |
| `AUTH_REQUIRED` | `1` | `1`: bắt buộc đăng nhập JWT cho `/chat`; `0`: cho phép chat không cần đăng nhập |
| `APP_DB` | `data/app.db` | Đường dẫn file SQLite lưu tài khoản và lịch sử hội thoại |
| `AUTH_SECRET` | *(tự sinh trong SQLite)* | Khóa bí mật ký JWT HS256 |
| `TOKEN_DAYS` | `7` | Số ngày hiệu lực của token đăng nhập |
| `FEEDBACK_FILE` | `eval/out/feedback.jsonl` | File JSONL ghi phản hồi người dùng từ `/feedback` |

## Endpoints API chính

| Method & Path | Mô tả |
| :--- | :--- |
| `GET /` | Giao diện web tĩnh (`frontend/`) |
| `GET /health` | Trả về chế độ hiện tại (`retriever`, `llm`, `rerank`, `auth`, `chat_mode`) |
| `POST /chat` | Gửi câu hỏi (kèm `filters`, `goal`, `history`, `conversation_id`, `thread_id`), trả luồng SSE (`conversation`, `route`, `query`, `advisor`, `sources`, token, `clarify`, `done`, `error`) |
| `POST /auth/register` · `POST /auth/login` · `GET /auth/me` | Đăng ký, đăng nhập (JWT) và lấy thông tin tài khoản hiện tại |
| `GET /profile` · `PUT /profile` | Đọc và cập nhật hồ sơ sinh viên (mục tiêu nghề, khóa học, ghi chú cá nhân) |
| `GET /conversations` · `GET /conversations/{cid}` · `DELETE /conversations/{cid}` | Quản lý lịch sử hội thoại theo người dùng |
| `GET /careers` · `GET /careers/{id}` · `POST /profile/parse` · `POST /recommend` | Tư vấn cá nhân hóa từ `advisor/` (không cần Ollama/Qdrant) |
| `POST /api/v1/recommendations/study-plan` | Gợi ý học phần theo học kỳ dựa trên kế hoạch đào tạo JSON (`api/recommendation.py`) |
| `POST /feedback` | Lưu đánh giá 👍/👎 và nhận xét vào `FEEDBACK_FILE` |

## Ví dụ truy xuất có bộ lọc

Lưu đoạn mã sau thành tệp Python ở thư mục gốc và chạy bằng `uv run --locked python <tên-tệp>.py`:

```python
import asyncio

from qdrant_client import models

from config import EmbeddingsConfig, QdrantConfig
from db import create_qdrant_client
from rag.embeddings import ModelEmbeddings, SparseEmbedding
from rag.retrieval import QdrantSearch


async def main():
    question = "Quy định về buộc thôi học"
    client = create_qdrant_client(QdrantConfig())
    try:
        searcher = QdrantSearch(collection_name="QQ", client=client)
        embedder = ModelEmbeddings(config=EmbeddingsConfig())
        doc_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value="regulation"),
                )
            ]
        )

        results = await searcher.hybrid_search(
            query_vector=await embedder.aembedding_query(question),
            sparse_vector=SparseEmbedding.sparse_query(question),
            filter=doc_filter,
            limit=5,
            format=True,
        )
        for point in results:
            print(point.title, "|", " / ".join(point.section_path), "|", point.url)
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
```

Cả `search()` và `hybrid_search()` mặc định trả về `QueryResponse` của Qdrant; đặt `format=True` để nhận `list[QueryPoint]`. Ở tầng API, có thể dùng [`MetadataFilter`](rag/retrieval/metadata.py) để tạo bộ lọc theo `category`, `exclude_category`, `doc_id`, `publisher`, `authority`, `language`, `region`, `section`, `published_from`, `published_to` và `valid_at`.

## Kiểm thử và đánh giá

### Kiểm thử tự động (`tests/` và `check_chunking.py`)

```powershell
# Kiểm tra chia đoạn (51 tài liệu -> 693 chunk với chunk_size=1500 mặc định)
uv run --locked python check_chunking.py

# Chạy nhanh toàn bộ test ở chế độ demo (không cần Qdrant/Ollama)
$env:RETRIEVER = 'fake'; $env:LLM = 'fake'; uv run --locked pytest -q

# Chạy toàn bộ test suite với Qdrant và Ollama thật
uv run --locked pytest -q
```

### Đánh giá chất lượng hệ thống (`eval/`)

Thư mục [`eval/`](eval/) chứa bộ dữ liệu đánh giá (`qa.jsonl` — 148 câu, `qa_followup.jsonl` — 12 hội thoại nối tiếp, `qa_roadmap.jsonl` — 24 bài toán lộ trình, `query_cases.jsonl` — 171 ca phân loại & viết lại truy vấn) cùng các script đo đạc và báo cáo tại [`eval/README.md`](eval/README.md) và [`eval/results.md`](eval/results.md):

```powershell
# Phân loại chủ đề truy vấn (dev/test)
uv run --locked python -m eval.run_queries --split dev
uv run --locked python -m eval.run_queries --split test

# So sánh truy xuất dense / sparse / hybrid trên Qdrant (thêm --rerank để đo cùng cross-encoder)
uv run --locked python -m eval.run_retrieval --mode qdrant --strategies dense,sparse,hybrid

# Đánh giá câu trả lời đầu-cuối (dùng --limit N hoặc --only id1,id2 để thử nhanh)
uv run --locked python -m eval.run_answers --limit 5

# Đánh giá lập lộ trình học theo kế hoạch đào tạo JSON
uv run --locked python -m eval.run_roadmap --limit 3
```

## Tư vấn cá nhân hoá (mapping, hồ sơ sinh viên, gợi ý lộ trình)

Module [`advisor/`](advisor/README.md) gồm ba phần:
- bảng liên kết nghề – kỹ năng – môn học ([`data/structured/career_skill_course_map.json`](data/structured/career_skill_course_map.json));
- xử lý hồ sơ sinh viên: trích từ câu chat, quy đổi điểm, tín chỉ nợ, mức thành thạo kỹ năng;
- thuật toán gợi ý: chấm điểm môn theo khoảng trống kỹ năng, rồi xếp lộ trình theo môn bắt buộc, nhóm tự chọn, điều kiện học phần và giới hạn tín chỉ.

Module không cần Ollama hay Qdrant:

```powershell
uv run --locked python -m advisor.recommend --text "Mình vừa học xong học kỳ 4 khóa 2026, muốn làm Data Engineer"
uv run --locked python -m eval.run_recommender --compare eval/out/roadmap/roadmap-qwen3_5_4b.summary.json
```

Trên 24 câu của `eval/qa_roadmap.jsonl`, thuật toán cho 100% lộ trình hợp lệ, so với 33,3% của chatbot LLM. Nó cũng chọn đúng 100% môn tự chọn mà tài liệu IUH gợi ý cho từng nghề, so với 33,3%. API có thêm `/careers`, `/profile/parse` và `/recommend`. Đặt `ADVISOR_IN_CHAT=1` để đưa lộ trình tính sẵn vào ngữ cảnh khi chatbot trả lời câu hỏi lộ trình.

## Cấu trúc mã nguồn

| Đường dẫn | Vai trò |
| :--- | :--- |
| [`pipline.py`](pipline.py) | Pipeline kiểm duyệt, chia đoạn, lưu PostgreSQL và nạp vector vào Qdrant |
| [`check_chunking.py`](check_chunking.py) | Script kiểm tra nhanh số lượng tài liệu, chunk và đầu sách giáo trình |
| [`advisor/`](advisor/) | Mapping nghề – kỹ năng – môn học, hồ sơ sinh viên, thuật toán gợi ý lộ trình |
| [`agent/`](agent/) | LangGraph Agent (`agent.py`), trình nạp mô hình (`models/loaders.py`) và prompt (`prompt/prompt.py`) |
| [`api/`](api/) | FastAPI SSE (`main.py`), dịch vụ truy xuất Qdrant (`rag_service.py`), tư vấn lộ trình (`recommend.py`, `recommendation.py`), xác thực/SQLite (`auth.py`), phản hồi (`feedback.py`) |
| [`frontend/`](frontend/) | Giao diện web chat tĩnh (HTML/CSS/JS, Markdown + trích dẫn tương tác) |
| [`rag/ingestion/`](rag/ingestion/) | Đọc Markdown, kiểm duyệt/lọc trùng, chia đoạn (`loaders.py`), tạo point (`indexer.py`), contextual injection (`injection.py`) |
| [`rag/embeddings/`](rag/embeddings/) | Dense embedding qua Ollama (`embedding.py`) và Sparse BM25 tiếng Việt (`helper.py`) |
| [`rag/retrieval/`](rag/retrieval/) | Truy xuất `dense`/`sparse`/`hybrid` RRF (`filtering.py`) và bộ lọc metadata (`metadata.py`) |
| [`rag/rerank/`](rag/rerank/) | Cross-encoder `BAAI/bge-reranker-v2-m3` (`cross_encoder.py`, `reranker.py`) |
| [`rag/generation/`](rag/generation/) | Viết lại truy vấn, phát hiện chủ đề, dựng prompt, stream SSE, kiểm tra môn học và số liệu |
| [`rag/verification/`](rag/verification/) | Kiểm chứng trích dẫn mệnh đề, số liệu, kế hoạch đào tạo JSON (`2023`/`2026`) và lộ trình học |
| [`db/`](db/) & [`alembic/`](alembic/) | Client/schema Qdrant, ORM PostgreSQL bất đồng bộ và migration Alembic |
| [`config/`](config/) | Cấu hình tập trung bằng `pydantic-settings` |
| [`common/`](common/) & [`utils/`](utils/) | Tiện ích UUID, logging, wrapper bất đồng bộ và hàm lưu DB |
| [`data/`](data/) | Dữ liệu thô (`raw/`), Markdown chuẩn hóa (`normalized/`), kế hoạch đào tạo JSON (`structured/`) |
| [`eval/`](eval/) | Bộ câu hỏi có nhãn, script đo đạc và kết quả đánh giá |
| [`tests/`](tests/) | Bộ kiểm thử tự động `pytest` |

## Giấy phép

Mã nguồn được phân phối theo [Apache License 2.0](LICENSE). Thông tin nguồn và giấy phép của từng tài liệu được lưu trong metadata của dữ liệu.
