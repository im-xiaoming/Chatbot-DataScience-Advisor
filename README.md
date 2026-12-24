# Chatbot Data Science Advisor

Hệ thống lập chỉ mục và truy xuất tài liệu tiếng Việt phục vụ tư vấn ngành Khoa học dữ liệu và tra cứu thông tin học vụ tại Trường Đại học Công nghiệp TP. Hồ Chí Minh (IUH). Kho dữ liệu bao gồm tuyển sinh, chương trình đào tạo, nghề nghiệp, xu hướng thị trường, quy chế, học bổng, học phí và hỗ trợ sinh viên.

Bản hiện tại có API FastAPI và giao diện chat web. API truy xuất tài liệu từ Qdrant, gửi các đoạn liên quan cho Ollama và trả dần câu trả lời kèm nguồn. SQLite lưu tài khoản và lịch sử hội thoại khi người dùng đăng nhập.

## Kiến trúc

```mermaid
flowchart LR
    A["Markdown đã chuẩn hóa"] --> B["Chia đoạn và tạo metadata"]
    B --> C["PostgreSQL<br/>docs và chunks"]
    B --> D["Vector dense và sparse"]
    D --> E["Qdrant<br/>Vector và payload"]
    Q["Câu hỏi và bộ lọc"] --> F["Dense và sparse prefetch"]
    E --> F
    F --> G["Hợp nhất thứ hạng bằng RRF"]
    G --> H["Đoạn trích và thông tin nguồn"]
```

- **PostgreSQL** lưu tài liệu và đoạn văn bản trong hai bảng `docs` và `chunks`. Alembic quản lý schema.
- **Qdrant** lưu một point cho mỗi đoạn, cùng hai named vector `dense` và `sparse`. Payload liên kết với PostgreSQL qua `doc_id` và `chunk_id`, đồng thời chứa tiêu đề, nội dung, mục và URL nguồn.
- **Dense retrieval** dùng `embeddinggemma-2:latest` qua Ollama. Model này tạo vector 768 chiều, khớp collection `QQ` và cấu hình indexing mặc định. **Sparse retrieval** dùng trọng số từ khóa tính trong pipeline kết hợp với IDF của Qdrant. Hybrid search hợp nhất hai danh sách theo thứ hạng bằng Reciprocal Rank Fusion (RRF).
- **Filtering** áp dụng điều kiện bắt buộc cho cả hai nhánh trước khi hợp nhất. Bộ lọc riêng của mỗi nhánh được kết hợp với bộ lọc chung bằng phép AND. Payload hỗ trợ các trường như `doc_id`, `category` và `published_date`.

## Yêu cầu môi trường

- Python 3.13 và [`uv`](https://docs.astral.sh/uv/getting-started/installation/) để cài phụ thuộc.
- Git for Windows (có Git Bash), Node.js LTS/npm để tải và build MCP Google Search.
- Docker Desktop đã khởi động và Docker Engine sẵn sàng. Docker chạy PostgreSQL 17, Qdrant và Ollama nếu máy chưa có Ollama cục bộ.
- Kết nối Internet lần chạy đầu để tải Python packages, các model Ollama và Chromium của Playwright. Model chat và embedding chiếm vài GB.
- PyTorch/TorchVision lấy từ wheel CUDA 13.2 được khai báo trong [pyproject.toml](pyproject.toml). Máy không có wheel tương thích cần điều chỉnh nguồn wheel theo môi trường.

## Chạy cục bộ trên Windows

Quick start trên Windows dùng **Git Bash**. Mở Docker Desktop và đợi Docker Engine sẵn sàng. Tại Git Bash:

```bash
cd /d/TT/Chatbot-DataScience-Advisor
./run.sh
```

Lệnh đầu tiên đồng bộ Python packages, khởi động PostgreSQL/Qdrant/Ollama, tải `embeddinggemma-2:latest` và `qwen3.5:4b`, build Google Search MCP, rồi tự lập chỉ mục dữ liệu vào collection `QQ` nếu collection chưa có điểm. Giữ terminal mở và truy cập [giao diện chat](http://127.0.0.1:8000).

Nếu repo được clone vào vị trí khác, thay `/d/TT/Chatbot-DataScience-Advisor` bằng đường dẫn Git Bash tương ứng. Script tạo `.env` từ `.env.example` với thông tin PostgreSQL chỉ dùng cho local. Hãy đổi mật khẩu trước khi mở database ra khỏi máy cá nhân.

Khi muốn lập lại chỉ mục sau khi sửa tài liệu, chạy `./run.sh --index`. Các điểm có ID ổn định sẽ được upsert vào `QQ`.

Kiểm tra API ở [`/health`](http://127.0.0.1:8000/health) và số điểm Qdrant bằng:

```bash
curl -s -X POST http://127.0.0.1:6333/collections/QQ/points/count \
  -H 'Content-Type: application/json' -d '{"exact":true}'
```

Đổi model chat hoặc context window khi app đang chạy trong **Model và cửa sổ ngữ cảnh** trên giao diện. Thay đổi áp dụng cho câu hỏi kế tiếp. Khi hỏi thông tin ngoài tài liệu IUH, agent có thể gọi Google Search qua MCP. Ở lần tìm Google đầu tiên, Playwright có thể mở cửa sổ Chrome for Testing để người dùng hoàn tất xác minh Google; trạng thái trình duyệt được lưu để dùng lại.

Để dừng app nhấn `Ctrl+C` trong terminal. Có thể dừng các container bằng `docker stop postgres_db ds-advisor-qdrant ds-advisor-ollama`.

Nếu muốn chỉ chạy chat với collection đã có, vẫn cần Qdrant, Ollama và model embedding đúng với vector của collection. Model `embeddinggemma-2:latest` tạo vector 768 chiều như collection `QQ` được dựng bởi hướng dẫn này.

Câu hỏi thử:

> Theo quy chế đào tạo tín chỉ ban hành năm 2025, sinh viên bị buộc thôi học trong những trường hợp nào?

`AUTH_REQUIRED=0` cho phép chat khi chưa đăng nhập. Đặt `AUTH_REQUIRED=1` trước khi khởi động API nếu muốn yêu cầu đăng nhập và lưu lịch sử theo tài khoản. Sau khi khởi động lại máy, mở Docker Desktop rồi chạy lại `./run.sh`.

Xem thêm biến môi trường và cách chạy đánh giá trong [tài liệu API](api/README.md).

## Ví dụ truy xuất có bộ lọc

Lưu ví dụ vào một tệp Python ở thư mục gốc và chạy bằng `uv run --locked python <tên-tệp>.py`. Ví dụ lọc nhóm `regulation` và in tiêu đề, mục cùng URL của các đoạn được tìm thấy.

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
            print(point.title, " / ".join(point.section_path), point.url)
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
```

Để giới hạn truy vấn vào một tài liệu cụ thể, dùng `FieldCondition` với `key="doc_id"` và giá trị lấy từ bảng `docs` hoặc payload. Cả `search()` và `hybrid_search()` mặc định trả response Qdrant. Với `format=True`, chúng trả `list[QueryPoint]`. Khi truy vấn thành công nhưng bộ lọc không khớp, danh sách điểm rỗng. Lỗi truy vấn được truyền về bên gọi.

## Kiểm chứng và đánh giá

Kiểm thử tích hợp trên collection `QQ` đã chạy truy vấn dense-only, sparse-only và hybrid. Với câu “Quy định về buộc thôi học”, bộ lọc theo `doc_id` của Quy chế đào tạo tín chỉ ban hành năm 2025 trả về 5 đoạn, tất cả thuộc đúng tài liệu. Các ca lọc xung đột, bộ lọc không khớp, thiếu vector và lỗi Qdrant `404` cũng đã được kiểm tra.

Để đánh giá chất lượng truy xuất, dùng cùng một tập câu hỏi có nhãn nguồn hoặc đoạn đúng cho cả ba chế độ. Báo cáo **Hit@5** cho tỷ lệ câu có ít nhất một kết quả đúng trong top 5, **MRR@5** cho thứ hạng của kết quả đúng đầu tiên và **p50/p95** cho độ trễ. Khi đánh giá bộ lọc, kiểm tra riêng tỷ lệ kết quả thỏa tất cả điều kiện bắt buộc. Repo chưa công bố kết quả benchmark trên tập câu hỏi có nhãn.

## Cấu trúc mã nguồn

| Đường dẫn | Vai trò |
| --- | --- |
| [`pipline.py`](pipline.py) | Điểm chạy pipeline lập chỉ mục |
| [`data/`](data/) | Nguồn thô và tài liệu Markdown đã chuẩn hóa |
| [`rag/ingestion/`](rag/ingestion/) | Đọc, chia đoạn và lập chỉ mục |
| [`rag/embeddings/`](rag/embeddings/) | Tạo vector dense và sparse |
| [`rag/retrieval/`](rag/retrieval/) | Truy xuất Qdrant, hợp nhất và lọc kết quả |
| [`rag/rerank/`](rag/rerank/) | Mô-đun cross-encoder |
| [`db/`](db/) và [`alembic/`](alembic/) | Kết nối, mô hình lưu trữ, payload index và migration |
| [`agent/`](agent/) và [`config/`](config/) | Cấu hình, trình nạp mô hình và prompt |

## Giấy phép

Mã nguồn được phân phối theo [Apache License 2.0](LICENSE). Thông tin nguồn và giấy phép của từng tài liệu được lưu trong metadata của dữ liệu.
