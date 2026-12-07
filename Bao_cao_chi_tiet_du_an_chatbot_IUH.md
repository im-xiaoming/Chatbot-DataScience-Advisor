# BÁO CÁO DỰ ÁN

## CHATBOT TƯ VẤN LỘ TRÌNH HỌC TẬP NGÀNH KHOA HỌC DỮ LIỆU IUH

Báo cáo tổng hợp các hạng mục đã thực hiện, kết quả đánh giá và công việc tiếp theo.

Căn cứ: slide `06.pptx`, mã nguồn và phép kiểm tra dữ liệu trong workspace.

## 1. Tóm tắt dự án

Dự án xây dựng chatbot hỗ trợ sinh viên ngành Khoa học Dữ liệu tại Trường Đại học Công nghiệp TP. Hồ Chí Minh (IUH). Hệ thống tập trung vào ba nhóm nhu cầu: định hướng nghề nghiệp, chọn môn và xây dựng lộ trình học theo học kỳ, cùng với tra cứu thông tin học vụ và xu hướng tuyển dụng.

Nhóm triển khai theo kiến trúc RAG (Retrieval-Augmented Generation). Tài liệu được thu thập và chuẩn hóa, chia thành các đoạn có metadata, chuyển thành vector và đưa vào quy trình truy xuất. Khi nhận câu hỏi, hệ thống tìm các đoạn liên quan, có thể xếp hạng lại, rồi tạo câu trả lời kèm nguồn. Giao diện web nhận phản hồi dạng luồng để hiển thị từng phần câu trả lời.

**Kết quả cần nhớ:** Theo kiểm tra hiện tại trong repo, 51 tài liệu được đưa vào bộ chia đoạn tạo thành 693 chunk; các ID chunk là duy nhất và danh mục có 7 đầu sách. Slide báo cáo ghi 137 kiểm thử tự động, bộ đánh giá 148 câu hỏi và 12 hội thoại nối tiếp. Trên biểu đồ tìm kiếm, Dense và Hybrid đạt Hit@5 99% và Recall@5 0,98; MRR lần lượt là 0,87 và 0,84.

| Hạng mục | Kết quả ghi nhận | Ý nghĩa |
|---|---:|---|
| Tài liệu qua luồng kiểm tra | 51 | Tập dữ liệu được dùng cho phép kiểm tra chia đoạn hiện tại |
| Chunk được tạo | 693 | Các đoạn có metadata và ID riêng |
| ID chunk trùng | 0 | Đạt điều kiện duy nhất trong kiểm tra hiện tại |
| Đầu sách trong danh mục | 7 | Danh mục học liệu có mặt trong tập chunk |
| Kiểm thử tự động | 137 | Số liệu nhóm báo cáo trên slide |
| Bộ đánh giá | 148 câu hỏi + 12 hội thoại | Kiểm tra câu hỏi đơn và ngữ cảnh nối tiếp |

## 2. Bài toán và mục tiêu

### 2.1. Bài toán

Sinh viên năm nhất thường phải tự tổng hợp thông tin từ nhiều nguồn trước khi quyết định học môn nào, theo hướng nghề nghiệp nào và cần chuẩn bị kỹ năng gì. Chương trình đào tạo, điều kiện học phần, thông báo học vụ, hồ sơ nghề và thông tin thị trường tuyển dụng nằm rải rác ở các tài liệu khác nhau. Việc tìm kiếm thủ công tốn thời gian và dễ nhầm giữa các khóa hoặc các phiên bản chương trình.

### 2.2. Mục tiêu

- Cung cấp thông tin có căn cứ về các vị trí nghề nghiệp trong ngành Khoa học Dữ liệu.
- Gợi ý môn học và lộ trình theo học kỳ dựa trên chương trình đào tạo.
- Giải thích các kỹ năng, chứng chỉ và kinh nghiệm thực tế thường được yêu cầu.
- Tổng hợp xu hướng công nghệ và nhu cầu tuyển dụng từ nguồn được lưu trong kho dữ liệu.
- Cá nhân hóa tư vấn theo mục tiêu nghề nghiệp của sinh viên.
- Giảm câu trả lời thiếu căn cứ bằng cách truy xuất tài liệu và trình bày nguồn.

## 3. Phạm vi và luồng hệ thống

Luồng xử lý chính của dự án gồm: **Thu thập dữ liệu → Làm sạch và chuẩn hóa → Chia chunk và gắn metadata → Tạo embedding → Lưu trữ vào cơ sở dữ liệu và Qdrant → Truy xuất, xếp hạng và trả lời trên giao diện.**

Ở thời điểm người dùng gửi câu hỏi, backend tiếp nhận câu hỏi cùng mục tiêu nghề nghiệp và bộ lọc nếu có. Bộ truy xuất chạy tìm kiếm ngữ nghĩa và từ khóa; các kết quả được sắp xếp, chọn làm ngữ cảnh cho mô hình trả lời. Backend phát các sự kiện như `route`, `sources`, `token` và `done` bằng Server-Sent Events (SSE). Giao diện dùng các sự kiện này để cập nhật câu trả lời, nguồn và trạng thái xử lý.

![Sơ đồ luồng xử lý dữ liệu và hỏi đáp của hệ thống](report_assets/so_do_luong_he_thong.png)

*Hình 1. Luồng dữ liệu từ thu thập đến truy xuất và phản hồi trên giao diện.*

**Phân biệt trạng thái:** Slide mô tả các module dữ liệu, embedding, Qdrant và reranking là phần nhóm đã làm. Tuy vậy, mục tiêu tuần tiếp theo vẫn nêu việc hoàn thiện embedding/lập chỉ mục và nối đầy đủ luồng Top-K, reranking, trả lời kèm nguồn. Vì vậy, báo cáo phân biệt “module đã triển khai” với “hoàn tất tích hợp và làm mới toàn bộ kho dữ liệu”.

## 4. Các hạng mục đã thực hiện

### 4.1. Thu thập, chuẩn hóa và kiểm tra dữ liệu

Nhóm thu thập tài liệu phục vụ tư vấn học tập và nghề nghiệp, sau đó tổ chức nội dung thành các tệp Markdown để pipeline có thể đọc thống nhất. Các nhóm dữ liệu trong kho gồm chương trình đào tạo, thông báo học vụ, quy chế, học bổng và học phí, hồ sơ nghề nghiệp, xu hướng thị trường và tài liệu học tập.

Mỗi tài liệu cần giữ đủ thông tin để nhận diện và truy lại nguồn, gồm tiêu đề, mã tài liệu, URL, nhóm nội dung và đơn vị phát hành. Với dữ liệu có mốc thời gian, ngày ban hành và ngày hết hiệu lực cần được lưu riêng. Nội dung bảng học phần cần giữ mã môn, tên môn, học kỳ, tín chỉ, nhóm bắt buộc/tự chọn và điều kiện học để hỗ trợ tư vấn chính xác.

| Nhóm trường | Ví dụ dữ liệu | Mục đích sử dụng |
|---|---|---|
| Nhận diện tài liệu | `doc_id`, tiêu đề, URL, đơn vị phát hành | Nhận biết và truy lại nguồn |
| Phân loại | `category`, ngôn ngữ, khu vực, mức độ thẩm quyền | Lọc đúng nhóm tài liệu và phạm vi |
| Hiệu lực | Ngày ban hành, ngày hết hiệu lực | Tránh dùng quy định đã cũ |
| Học phần | Mã môn, tên, học kỳ, tín chỉ, nhóm môn | Tư vấn chọn môn và khối lượng học |
| Điều kiện học | Môn tiên quyết, học trước, song hành | Kiểm tra thứ tự đăng ký môn |

Pipeline hiện có bước kiểm tra cấu trúc metadata, trường bắt buộc, URL HTTP/HTTPS, nội dung không rỗng và định dạng ngày. Tài liệu có cờ cần duyệt được tách khỏi nhóm đã qua kiểm tra để người phụ trách đối chiếu với nguồn gốc. Loader cũng hỗ trợ đánh dấu tài liệu trùng và chỉ giữ bản được chọn trong luồng xử lý.

**Kết quả dữ liệu:** Phép kiểm tra `checked_only` trong repo xác nhận 51 tài liệu được xử lý. Đây là số tài liệu đầu vào của phép chia chunk hiện tại, không đồng nghĩa mọi nội dung đã được người có thẩm quyền xác nhận độc lập.

### 4.2. Chia chunk và gắn metadata

Tài liệu Markdown trước hết được tách theo tiêu đề từ cấp `#` đến `#####` để giữ ngữ cảnh của chương, học kỳ hoặc nhóm môn. Sau đó, các phần dài được chia tiếp bằng bộ chia đệ quy; thứ tự ưu tiên điểm tách là đoạn văn, xuống dòng, dấu chấm, khoảng trắng rồi mới đến ký tự. Cấu hình hiện tại đặt `chunk_size` 1.500 ký tự và `chunk_overlap` 200 ký tự.

Mỗi chunk kế thừa metadata của tài liệu và đường dẫn tiêu đề trong `section_path`. Loader tạo `doc_id` từ tiêu đề tài liệu và tạo `chunk_id` theo thứ tự của đoạn. Nhờ vậy, kết quả truy xuất có thể được gắn với đúng tài liệu, URL và mục nguồn thay vì chỉ trả về một đoạn văn rời rạc.

**Kết quả đã xác minh:** 51 tài liệu → 693 chunk; 693 `chunk_id` không trùng nhau; danh mục có 7 đầu sách và các đoạn của danh mục đều nằm trong tập chunk. Các số liệu này được xác nhận bằng `check_chunking.py` trong workspace.

| Bước xử lý | Thao tác | Đầu ra cần giữ |
|---|---|---|
| Tách Markdown | Chia theo tiêu đề `#` đến `#####` | Ngữ cảnh mục/học kỳ |
| Gắn đường dẫn mục | Tạo `section_path` từ các tiêu đề cha | Vị trí đoạn trong tài liệu |
| Chia đoạn dài | Recursive splitter, tối đa 1.500 ký tự, overlap cấu hình 200 | Đoạn vừa đủ để truy xuất |
| Gán định danh | Tạo `doc_id` và `chunk_id` | Khả năng nối chunk về tài liệu |
| Kiểm tra | Đếm tài liệu, chunk, ID và danh mục | 51 tài liệu, 693 chunk, 7 đầu sách |

### 4.3. Embedding và biểu diễn nội dung

Embedding chuyển văn bản thành vector số để tìm các đoạn gần nghĩa với câu hỏi, kể cả khi cách diễn đạt giữa câu hỏi và tài liệu khác nhau. Cấu hình dự án sử dụng mô hình embedding Qwen3-Embedding 4B cho nhánh vector ngữ nghĩa. Hệ thống đồng thời xây dựng vector sparse để giữ khả năng đối sánh từ khóa và thuật ngữ cụ thể.

Hai kiểu biểu diễn có vai trò bổ sung: dense embedding hỗ trợ tìm theo ý nghĩa; sparse embedding hữu ích khi câu hỏi chứa tên môn, mã môn, thuật ngữ hoặc cụm từ cần khớp trực tiếp. Việc kết hợp giúp giảm tình huống chỉ dựa vào một loại tín hiệu truy xuất.

| Cách biểu diễn | Tín hiệu chính | Ví dụ tình huống phù hợp |
|---|---|---|
| Dense vector | Mức gần nhau về ngữ nghĩa | Câu hỏi diễn đạt khác câu trong tài liệu |
| Sparse vector | Từ khóa và thuật ngữ xuất hiện trực tiếp | Mã môn, tên riêng, cụm từ quy chế |

### 4.4. Database, Qdrant, Hybrid Search và Filtering

Qdrant lưu vector cùng payload metadata để phục vụ truy xuất. Thiết kế dữ liệu còn sử dụng cơ sở dữ liệu quan hệ cho thông tin tài liệu và chunk; Qdrant đảm nhiệm tra cứu vector. Khi tìm kiếm hybrid, hệ thống lấy ứng viên từ nhánh dense và sparse rồi hợp nhất thứ hạng bằng Reciprocal Rank Fusion (RRF).

Bộ lọc metadata giúp thu hẹp kết quả trước khi đưa vào ngữ cảnh. Các trường được hỗ trợ trong code gồm nhóm tài liệu, loại trừ nhóm, `doc_id`, đơn vị phát hành, độ tin cậy của nguồn, ngôn ngữ, khu vực, mục trong tài liệu và khoảng ngày ban hành/hiệu lực. Đây là phần quan trọng với dữ liệu học vụ vì chương trình và điều kiện môn học có thể thay đổi theo khóa.

**Ý nghĩa với tư vấn học tập:** Nếu không lọc theo phiên bản chương trình hoặc thời điểm hiệu lực, kết quả có thể chứa thông tin đúng với khóa khác nhưng sai với sinh viên đang hỏi. Metadata là cơ sở để kiểm soát phạm vi này.

### 4.5. Cross-Encoder Reranking

Sau bước truy xuất ban đầu, cross-encoder nhận từng cặp (câu hỏi, đoạn văn) và chấm mức liên quan. Các ứng viên được xếp hạng lại để đưa những đoạn phù hợp hơn lên trước và giới hạn số đoạn chuyển sang bước tạo câu trả lời. Dự án cấu hình mô hình BAAI/bge-reranker-v2-m3 cho bước này.

Reranking khác với embedding: embedding giúp tìm một tập ứng viên lớn nhanh; cross-encoder đánh giá trực tiếp từng cặp câu hỏi–đoạn văn để sắp xếp lại tập ứng viên đó. Đây là bước có chi phí tính toán cao hơn, vì vậy hệ thống chỉ áp dụng sau truy xuất và giới hạn `top_k`.

### 4.6. Frontend, API và streaming

Backend FastAPI cung cấp endpoint chat và stream nội dung qua SSE. Các sự kiện `sources` giúp giao diện hiển thị tài liệu tham khảo; các sự kiện `token` cho phép hiện câu trả lời dần thay vì chờ toàn bộ phản hồi. Sự kiện `done` trả thông tin kết thúc, trích dẫn và thời gian xử lý.

Giao diện web hỗ trợ đăng nhập/đăng ký, lưu lịch sử hội thoại cho người dùng đã đăng nhập, chọn mục tiêu nghề nghiệp và gửi bộ lọc cho câu hỏi. Lịch sử được lưu ở SQLite; khi bật xác thực, API kiểm soát quyền truy cập hội thoại theo tài khoản.

### 4.7. Unit Test và Evaluation

Slide tổng kết ghi nhận 137 kiểm thử tự động, bộ đánh giá gồm 148 câu hỏi và 12 hội thoại hỏi tiếp. Tập 148 câu gồm câu hỏi trong phạm vi dữ liệu và câu hỏi ngoài phạm vi; các nhóm chức năng bao gồm hỏi đáp ngành học, nghề nghiệp, chọn môn theo học kỳ, xu hướng tuyển dụng và yêu cầu tốt nghiệp. Hội thoại nối tiếp kiểm tra việc hiểu lịch sử khi câu hỏi sau phụ thuộc câu trước.

Kiểm thử đơn vị giúp phát hiện lỗi trong các module như nạp và chia dữ liệu, xử lý metadata, tìm kiếm, reranking, prompt và API. Evaluation đo chất lượng truy xuất trên danh sách tài liệu liên quan. Hai loại kiểm tra này trả lời các câu hỏi khác nhau: unit test kiểm tra hành vi code; retrieval evaluation kiểm tra kết quả tìm kiếm trên bộ câu hỏi có nhãn.

## 5. Phân công công việc

| Hạng mục | Người phụ trách | Sản phẩm/chức năng |
|---|---|---|
| Unit test và evaluation | Lê Quang Đỉnh, Nhật Trường | Kiểm tra module và đo chất lượng retrieval |
| Frontend, streaming | Lê Quang Đỉnh, Nguyễn Đặng Thái Bảo | Giao diện chat, SSE, token và lịch sử |
| Chunking, embedding, cross-encoding | Nguyễn Minh, Thọ Trần | Chia đoạn, biểu diễn vector, xếp hạng lại |
| Thu thập và xử lý dữ liệu | Phan Thành Đạt | Tập Markdown và kiểm tra dữ liệu |
| Database, Qdrant, retrieval, filtering | Nguyễn Minh, Nguyễn Thành | Lưu trữ, hybrid search và lọc metadata |

Các phần có giao nhau được phối hợp theo luồng: dữ liệu chuẩn hóa cần thống nhất schema với ingestion; metadata và embedding cần thống nhất payload với Qdrant; API và frontend cần thống nhất định dạng sự kiện SSE và nguồn được hiển thị.

## 6. Kết quả đánh giá tìm kiếm

Slide báo cáo so sánh ba phương án Dense, Hybrid (phương án đang dùng) và Sparse. Ký hiệu: `N` là số câu hỏi; `Gᵢ` là tập tài liệu đúng đã gán nhãn cho câu hỏi i; `Rᵢ(k)` là k tài liệu được truy xuất; `rankᵢ` là thứ hạng của tài liệu đúng đầu tiên.

**Hit@k** đo liệu top k có tìm trúng ít nhất một tài liệu đúng hay không:

> Hit@k = (1/N) × Σᵢ₌₁ᴺ I(Gᵢ ∩ Rᵢ(k) ≠ ∅)

Trong đó `𝟙[điều kiện]` bằng 1 nếu điều kiện đúng và bằng 0 nếu không.

**Recall@k** đo tỷ lệ các tài liệu đúng được tìm thấy trong top k, sau đó lấy trung bình trên N câu hỏi:

> Recall@k = (1/N) × Σᵢ₌₁ᴺ |Gᵢ ∩ Rᵢ(k)| / |Gᵢ|

**MRR** đo vị trí của tài liệu đúng đầu tiên trong danh sách kết quả:

> MRR = (1/N) × Σᵢ₌₁ᴺ 1 / rankᵢ

Các chỉ số có cách đọc khác nhau: Hit@k quan tâm “có trúng hay không”; Recall@k quan tâm “tìm đủ bao nhiêu tài liệu đúng”; MRR quan tâm “tài liệu đúng xuất hiện cao đến đâu”.

| Chỉ số | Dense | Hybrid (đang dùng) | Sparse |
|---|---:|---:|---:|
| Hit@1 | 78% | 72% | 51% |
| Hit@3 | 97% | 96% | 79% |
| Hit@5 | 99% | 99% | 84% |
| Recall@5 | 0,98 | 0,98 | 0,82 |
| MRR | 0,87 | 0,84 | 0,65 |

![Biểu đồ so sánh các chỉ số retrieval](report_assets/bieu_do_retrieval.png)

*Hình 2. So sánh Dense, Hybrid và Sparse theo các số liệu trên slide; Recall@5 và MRR được biểu diễn trên thang phần trăm để cùng đọc trên một trục.*

- **Hit@1:** Dense 78%; Hybrid 72%; Sparse 51%.
- **Hit@3:** Dense 97%; Hybrid 96%; Sparse 79%.
- **Hit@5:** Dense 99%; Hybrid 99%; Sparse 84%.
- **Recall@5:** Dense 0,98; Hybrid 0,98; Sparse 0,82.
- **MRR:** Dense 0,87; Hybrid 0,84; Sparse 0,65.

**Diễn giải quan trọng:** Hybrid cải thiện rõ so với chỉ dùng Sparse, đặc biệt ở Hit@5 và Recall@5. Tuy nhiên, biểu đồ không cho thấy Hybrid vượt Dense ở mọi chỉ số: Dense cao hơn Hybrid ở Hit@1, Hit@3 và MRR; hai phương án bằng nhau ở Hit@5 và Recall@5. Vì vậy, nên mô tả Hybrid là lựa chọn hiện đang dùng, đồng thời tránh tuyên bố rằng Hybrid luôn chính xác hơn Dense nếu chưa có thêm phân tích.

Hit@5 đạt 99% có nghĩa gần như mọi câu hỏi trong phép đo đều có ít nhất một tài liệu đúng trong năm kết quả đầu. Recall@5 0,98 cho thấy phần lớn tài liệu đúng được thu hồi. MRR 0,84 cho biết tài liệu đúng đầu tiên thường nằm ở thứ hạng cao, nhưng không nên diễn giải thành xác suất 84% trả lời đúng.

## 7. Trạng thái, giới hạn và điểm cần chú ý

- Số lượng tài liệu và chunk phản ánh snapshot dữ liệu hiện tại. Repo kiểm tra 51 tài liệu và 693 chunk. Một báo cáo kỹ thuật cũ trong workspace ghi 870 chunk ở cấu hình trước; không trộn số đó với kết quả hiện tại.
- Slide không ghi rõ số câu, ngày chạy và phiên bản dữ liệu dùng riêng cho biểu đồ retrieval. Bộ 148 câu và 12 hội thoại được nêu ở slide kết quả, nhưng chưa xác định rõ biểu đồ metric sử dụng toàn bộ tập này hay một tập con.
- Các chỉ số truy xuất đo khả năng tìm đúng nguồn, không tự chứng minh câu trả lời cuối cùng đầy đủ hoặc chính xác. Cần tiếp tục đánh giá căn cứ câu trả lời, trích dẫn đúng nguồn, xử lý câu hỏi ngoài phạm vi và kiểm soát thông tin theo khóa.
- Tư vấn môn học cần nhận biết khóa và phiên bản chương trình, đồng thời kiểm tra môn tiên quyết, song hành, nhóm tự chọn và tổng tín chỉ. Không nên kết luận lộ trình chỉ dựa trên tên môn hoặc kết quả tìm kiếm chung.
- Phần slide mô tả module embedding, Qdrant và reranking, đồng thời vẫn đặt việc làm mới kho dữ liệu và tích hợp end-to-end ở mục tiêu tuần tiếp theo. Nên ghi rõ phạm vi đã chạy trên dữ liệu nào khi bàn giao hoặc trình bày.

## 8. Kế hoạch tiếp theo

### 8.1. Hoàn thiện cơ sở tri thức

Rà soát metadata và nguồn của các tài liệu đã duyệt; tạo embedding cho đúng tập dữ liệu; nạp hoặc cập nhật vector và payload trên Qdrant; kiểm tra số điểm và khả năng lọc theo khóa, nhóm tài liệu và ngày hiệu lực.

### 8.2. Hoàn thiện luồng hỏi đáp

Nối thống nhất frontend, API, truy xuất `top_k`, reranking và sinh câu trả lời. Kiểm tra sự kiện nguồn và trích dẫn hiển thị đúng; kiểm tra cả luồng câu hỏi tiếp nối và câu hỏi thiếu thông tin.

### 8.3. Hoàn thiện tư vấn lộ trình

Kết hợp mục tiêu nghề nghiệp với kỹ năng và học phần liên quan. Bổ sung bước xác định khóa học của sinh viên, kiểm tra tiên quyết, môn song hành, nhóm tự chọn và tổng tín chỉ trước khi đưa ra đề xuất theo học kỳ.

### 8.4. Tích hợp và kiểm thử đầu cuối

Thống nhất schema giữa dữ liệu, backend và giao diện; chạy bộ câu hỏi mẫu qua toàn bộ hệ thống; ghi lại phiên bản dữ liệu, cấu hình retrieval, `top_k`, reranking và kết quả metric. Bổ sung các ca kiểm thử cho lỗi kết nối, bộ lọc không khớp, thiếu tài liệu và trích dẫn sai.

## 9. Kết luận

Nhóm đã xây dựng được các thành phần chính của một chatbot tư vấn ngành Khoa học Dữ liệu: chuẩn hóa dữ liệu, chia chunk có metadata, tạo biểu diễn vector, truy xuất Dense/Sparse/Hybrid, lọc theo metadata, reranking, giao diện chat streaming và bộ kiểm thử/đánh giá. Điểm mạnh của dự án là gắn quá trình trả lời với kho tài liệu và nguồn có thể truy lại.

Kết quả tìm kiếm trên slide cho thấy Dense và Hybrid đều có khả năng đưa tài liệu đúng vào top 5 ở mức cao; Hybrid vượt Sparse nhưng chưa vượt Dense ở tất cả chỉ số. Trọng tâm giai đoạn tiếp theo là thống nhất phiên bản dữ liệu, hoàn thiện index Qdrant, kiểm thử luồng đầu cuối và kiểm tra tính đúng đắn của câu trả lời theo từng khóa và nguồn.

## Phụ lục. Căn cứ số liệu

- Slide `06.pptx`: bài toán, phân công, luồng hệ thống, metric tìm kiếm, kết quả tuần và mục tiêu tuần tiếp theo.
- Hình 1 và Hình 2: sơ đồ hệ thống và biểu đồ được dựng lại từ luồng và số liệu trong slide để báo cáo dễ đọc.
- `check_chunking.py`: xác nhận 51 tài liệu, 693 chunk ID duy nhất và 7 đầu sách trong danh mục.
- `config/config.py` và `rag/ingestion/loaders.py`: cấu hình chunk size/overlap, cách tách Markdown và gắn metadata.
- `rag/embeddings`, `rag/retrieval` và `rag/rerank`: các thành phần embedding, lọc/truy xuất và reranking.
- `eval/README.md`: mô tả bộ câu hỏi evaluation, bộ hội thoại nối tiếp và các phép đo retrieval/answer.

**Ghi chú về số liệu cũ:** Một báo cáo kỹ thuật lưu trong workspace ghi 870 chunk theo snapshot/cấu hình trước. Phép kiểm tra hiện tại chạy thành công và trả về 693 chunk; báo cáo này dùng 693 làm mốc hiện tại và giữ kết quả retrieval theo đúng các giá trị trình bày trên slide.
