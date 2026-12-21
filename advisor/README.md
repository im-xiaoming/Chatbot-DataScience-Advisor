# Tư vấn cá nhân hoá: Mapping nghề – kỹ năng – môn học, Student Profile, Recommendation

Module `advisor/` gợi ý môn học và lộ trình theo nghề mục tiêu và hồ sơ của từng sinh viên ngành Khoa học dữ liệu IUH.
Kết quả tất định, không gọi LLM. Mọi lộ trình được kiểm lại bằng `rag/verification/roadmap.py`, cùng bộ kiểm tra nhóm dùng để chấm chatbot.

```mermaid
flowchart LR
    T["Câu chat / form hồ sơ"] --> P["profile.py<br/>trích + chuẩn hoá + phân tích"]
    P --> R["recommend.py<br/>chấm điểm môn"]
    M["career_skill_course_map.json<br/>nghề – kỹ năng – môn"] --> R
    K["Kế hoạch đào tạo JSON<br/>2023 / 2026"] --> P
    K --> X["recommend.py<br/>xếp lộ trình theo ràng buộc"]
    R --> X
    X --> V["validate_roadmap"]
    X --> O["API /recommend · Markdown · nguồn [1] cho chatbot"]
```

| File | Vai trò |
| --- | --- |
| [`data/structured/career_skill_course_map.json`](../data/structured/career_skill_course_map.json) | Bảng mapping: 5 nghề, 20 kỹ năng, 59 học phần (80 liên kết môn – kỹ năng), nguồn của từng nghề |
| [`mapping.py`](mapping.py) | Đọc bảng, tra nghề / kỹ năng / môn, kiểm tra toàn vẹn với kế hoạch đào tạo |
| [`profile.py`](profile.py) | Student Profile: model, trích từ câu tiếng Việt, gộp qua nhiều lượt, quy đổi điểm, phân tích |
| [`recommend.py`](recommend.py) | Thuật toán gợi ý: chấm điểm môn, xếp lộ trình, độ phủ kỹ năng, gợi ý tự học, CLI |
| [`chat.py`](chat.py) | Nối vào agent: dựng hồ sơ từ hội thoại, đưa lộ trình tính sẵn vào NGỮ CẢNH |
| [`../api/recommend.py`](../api/recommend.py) | API `/careers`, `/careers/{id}`, `/profile/parse`, `/recommend` |
| [`../eval/run_recommender.py`](../eval/run_recommender.py) | Chấm thuật toán trên `eval/qa_roadmap.jsonl` |

## 1. Mapping nghề – kỹ năng – môn học

```
nghề --trọng số 1.0 / 0.6 / 0.3--> kỹ năng <--mức 1.0 / 0.5 + căn cứ-- học phần
```

- **Nghề** gồm Data Analyst, Data Engineer, Data Scientist, Machine Learning Engineer và Business Intelligence Analyst. Kỹ năng và công cụ của mỗi nghề lấy từ hồ sơ nghề và tin tuyển dụng mẫu trong `data/normalized/career_role/` (ITviec, CareerLink, O\*NET). Nguồn được ghi ở khoá `sources`.
- **Trọng số kỹ năng của nghề** có ba mức: 1.0 là cốt lõi, có trong mục "Các kỹ năng trong hồ sơ nghề"; 0.6 là quan trọng, xuất hiện trong tin tuyển dụng; 0.3 là hữu ích.
- **Liên kết môn – kỹ năng** có mức 1.0 (môn tập trung vào kỹ năng) hoặc 0.5 (môn đóng góp một phần). Mỗi liên kết ghi căn cứ:
  - `iuh_goi_y`: có trong tài liệu *Gợi ý liên hệ học phần IUH khóa 2023 với kỹ năng nghề dữ liệu*, gồm 8 môn. Hệ số căn cứ là 1.0.
  - `ten_mon`: suy từ tên học phần. Hệ số căn cứ là 0.8. Câu giải thích luôn ghi "cần đề cương môn để xác nhận", để chatbot không khẳng định quá mức (giống quy tắc trong `INTENT_RULES["career"]`).
- Mã môn dùng chung cho hai khoá. Thuật toán luôn lọc theo kế hoạch đúng khoá, nên môn chỉ có ở khoá 2026 (ví dụ 2101566 Kiến trúc lưu trữ phân tán) không bao giờ được gợi ý cho khoá 2023.
- `Mapping.check_integrity()` kiểm tra mọi mã môn có trong kế hoạch, tên môn khớp, kỹ năng và nguồn tồn tại, và mỗi kỹ năng quan trọng của nghề có ít nhất một môn rèn. Test `test_mapping_matches_both_curricula` chạy hàm này.

**Sửa bảng:** thêm hoặc chỉnh trong file JSON rồi chạy `uv run pytest -q tests/test_advisor.py`. Khi có đề cương môn, đổi căn cứ của liên kết đã xác nhận sang một căn cứ mới (ví dụ `de_cuong`) và thêm hệ số vào `BASIS_FACTOR`.

## 2. Student Profile

`StudentProfile` (Pydantic) có các trường đều tuỳ chọn, để hồ sơ dựng dần qua nhiều lượt chat:

| Trường | Ý nghĩa |
| --- | --- |
| `cohort` | Khoá có kế hoạch: `2023` hoặc `2026`. `K22` được đổi thành `2026` (năm = 2004 + K). |
| `current_semester` | Học kỳ sắp học hoặc đang học (1–9) |
| `career_goal`, `secondary_goals` | Nghề mục tiêu và các nghề đang cân nhắc. Tên tự do được chuẩn hoá về id nghề. |
| `interests`, `self_skills` | Chủ đề quan tâm; kỹ năng tự khai với mức 1–3 |
| `grades`, `completed`, `failed` | Điểm theo mã môn (thang 10, chữ A+…F, đạt/không đạt), môn đã đạt, môn chưa đạt |
| `target_semesters` | Học kỳ cần lập lộ trình |
| `max_credits` | Giới hạn tín chỉ mỗi học kỳ, từ 12 đến 30 |
| `assume_on_track` | Coi môn bắt buộc của các học kỳ trước là đã đạt khi không có bảng điểm |

**Trích từ câu chat** (`extract_profile`, dùng luật, không gọi LLM): nhận khoá, học kỳ hiện tại ("sắp vào học kỳ 4" → 4, "vừa học xong học kỳ 4" → 5, "năm 3" → 5), học kỳ cần lập ("học kỳ 5 và 6", "từ học kỳ 5 đến học kỳ 8", "kỳ tiếp theo"), nghề, kỹ năng đã biết hoặc quan tâm theo từng vế câu ("biết SQL cơ bản và thích dữ liệu lớn"), môn đạt/rớt kèm điểm ("rớt Hệ cơ sở dữ liệu", "Máy học 8.5"), giới hạn tín chỉ. Khi sinh viên còn phân vân ("chưa biết nên làm DA hay DE"), hệ thống không chốt nghề mà đưa các nghề đó vào `secondary_goals`. `merge_profile` gộp kết quả qua các lượt.

**Phân tích** (`analyze_profile`) theo *Quy chế đào tạo tín chỉ 2025*:
- Quy đổi điểm theo Bảng 2: học phần phân mức đạt khi từ 4.0; GDTC, GDQP-AN và chứng chỉ đạt (P) khi từ 5.0 và không tính vào điểm trung bình.
- Tính ĐTBHLTL thang 4 trên các môn đã khai, số tín chỉ đã đạt và tín chỉ nợ.
- Cảnh báo theo Điều 12.1: nợ quá 24 tín chỉ, hoặc ĐTBHLTL dưới 1.20 / 1.40 / 1.60 / 1.80 theo năm học.
- Phân biệt môn **đã học** (đủ điều kiện "học trước", kể cả chưa đạt) với môn **đã đạt** (đủ điều kiện "tiên quyết").
- Tính mức thành thạo kỹ năng: `1 − Π(1 − mức_liên_kết × hệ_số_căn_cứ × hệ_số_điểm)` trên các môn đã đạt, rồi gộp với kỹ năng tự khai (mức 1/2/3 tương ứng 0.3/0.5/0.7).
- Ghi rõ các giả định (`assumed_passed`) và báo mã môn thuộc khoá khác.

## 3. Thuật toán Recommendation

**Bước 1: chấm điểm môn.** Đây là lọc theo nội dung trên vector kỹ năng, cộng thêm luật của chương trình:

```
nhu_cầu[k] = trọng_số_mục_tiêu[k] × (1 − thành_thạo[k])
liên_quan  = Σ_k nhu_cầu[k] × mức_liên_kết(môn, k) × hệ_số_căn_cứ      (chuẩn hoá 0..1 trên kế hoạch)
điểm       = 0.55·liên_quan + 0.20·IUH_gợi_ý + 0.15·mở_khoá + 0.10·hợp_năng_lực
```

- `trọng_số_mục_tiêu`: nghề chính ×1.0, nghề phụ ×0.5, chủ đề quan tâm +0.5. Chưa có mục tiêu thì mọi kỹ năng nhận trọng số 0.5, và hệ thống tính thêm `career_fit` (độ phù hợp với từng nghề).
- `IUH_gợi_ý` bằng 1 nếu tài liệu của IUH nêu đích danh môn cho nghề mục tiêu.
- `mở_khoá` là số môn phía sau cần môn này (bắc cầu qua học trước / tiên quyết / song hành).
- `hợp_năng_lực` là hệ số điểm trung bình của các môn đã học có chung kỹ năng.

Khoảng trống kỹ năng làm điểm thay đổi theo từng sinh viên: ai đã giỏi SQL thì môn truy vấn được ưu tiên thấp hơn.

**Bước 2: xếp lộ trình** cho các học kỳ được hỏi. Các học kỳ trung gian cũng được mô phỏng để giữ đúng trạng thái.
1. Môn học lại hoặc môn bị dời được xếp trước. Môn đang chặn nhiều môn khác đứng đầu.
2. Mọi môn bắt buộc của học kỳ đều được xếp. Thuật toán không bỏ môn bắt buộc chỉ vì điểm thấp.
3. Với mỗi nhóm tự chọn, chọn môn có điểm cao nhất cho tới khi đủ `courses_to_select` môn và `credits_to_complete` tín chỉ, kèm tối đa 3 phương án thay thế.
4. Ràng buộc môn theo quy chế: tiên quyết phải đạt ở học kỳ trước; học trước chỉ cần đã học ở học kỳ trước; song hành học cùng kỳ hoặc trước. Môn chưa đủ điều kiện được dời sang học kỳ sau, có ghi chú.
5. Tín chỉ nằm trong `[12, max_credits]`. Nếu vượt, hệ thống dời trước môn không chặn môn nào và có điểm thấp. Học kỳ cuối được phép dưới 12 tín chỉ.

Đầu ra (`Recommendation`) gồm:
- Lộ trình kèm lý do từng môn: kỹ năng rèn được, mức quan trọng với nghề, căn cứ, môn được mở khoá.
- Phương án tự chọn khác.
- Độ phủ kỹ năng của nghề ở ba mốc: hiện tại, sau lộ trình, cuối chương trình.
- Gợi ý tự học: kỹ năng cốt lõi mà môn bắt buộc chưa phủ, kèm môn tự chọn còn chọn được, và công cụ trong tin tuyển dụng mẫu như Power BI, PySpark.
- Kết quả `validate_roadmap` và các cảnh báo.

## 4. Đánh giá

`uv run python -m eval.run_recommender --compare eval/out/roadmap/roadmap-qwen3_5_4b.summary.json` chạy 24 câu của `eval/qa_roadmap.jsonl`. Hồ sơ được trích từ chính câu hỏi. Các chỉ số giống `eval/run_roadmap.py`:

| Chỉ số | Thuật toán gợi ý | Chatbot LLM (qwen3.5:4b) |
|---|---|---|
| Trích đúng hồ sơ (khoá, học kỳ, nghề) | 100% | – |
| Mã môn hợp lệ | 100% | 92,6% |
| Môn đúng học kỳ | 100% | 78,1% |
| Vi phạm tiên quyết / học trước | 0 | 2 |
| Vi phạm tín chỉ | 0 | 22 |
| Đủ môn bắt buộc (must_include_recall) | 100% | 22,2% |
| Có môn IUH gợi ý cho nghề (should_include_hit) | 100% | 33,3% |
| Môn sai học kỳ / sai khoá (must_not_include) | 0 | 9 |
| Lộ trình hợp lệ | 100% | 33,3% |
| Thời gian trung bình | ~5 ms | ~83 s |

Cách đọc kết quả:
- Đủ môn bắt buộc đạt 100% phần lớn là do thiết kế, vì thuật toán luôn xếp môn bắt buộc. Chỉ số phân biệt thật là `should_include_hit`, tức chọn đúng môn tự chọn theo nghề. Chỉ số này có 5 câu (khoá 2023).
- 24 câu hỏi được viết theo cùng một kiểu, nên tỉ lệ trích hồ sơ 100% chưa nói được độ bền với câu tự do. Nên bổ sung câu viết tay khác kiểu.
- Bảng mapping có 72/80 liên kết môn – kỹ năng (51/59 môn) chỉ có căn cứ `ten_mon`, cần đề cương để xác nhận.

## 5. Dùng

```bash
# CLI
uv run python -m advisor.recommend --text "Mình vừa học xong học kỳ 4 khóa 2026, muốn làm Data Engineer"
uv run python -m advisor.recommend --cohort 2023 --semester 5 --targets 5,6 --goal "Data Scientist" --failed 2101436 --json

# API (chạy cùng api.main, không cần Ollama/Qdrant cho các endpoint này)
curl -X POST localhost:8000/recommend -H "Content-Type: application/json" \
     -d '{"profile": {"cohort": "2026", "career_goal": "Data Analyst"}, "text": "mình sắp vào học kỳ 5, rớt Hệ cơ sở dữ liệu"}'
```

**Nối vào chatbot.** Đặt `ADVISOR_IN_CHAT=1` trước khi chạy API. Với câu hỏi xin lộ trình hoặc chọn môn mà hồ sơ đã có khoá và học kỳ, node `search_documents` sẽ:
- đặt lộ trình tính sẵn làm nguồn [1] của NGỮ CẢNH;
- gửi sự kiện SSE `advisor` (hồ sơ, lộ trình, kết quả kiểm tra);
- để LLM chỉ việc trình bày lại và trích dẫn.

Cờ này mặc định tắt. Trước khi bật, nên đo lại bằng `ADVISOR_IN_CHAT=1 uv run python -m eval.run_roadmap` để so với lần chạy chatbot hiện tại.

## 6. Giới hạn và hướng phát triển

- Liên kết `ten_mon` cần đề cương môn để xác nhận. Trọng số 0.55 / 0.20 / 0.15 / 0.10 được chọn theo kinh nghiệm, chưa tinh chỉnh trên phản hồi của sinh viên. Có thể học lại các trọng số từ `eval/out/feedback.jsonl` khi có đủ dữ liệu.
- Kế hoạch đào tạo chỉ ghi các quan hệ môn có in trong bảng (15–16 quan hệ mỗi khoá). Thuật toán không suy thêm quan hệ nào.
- Giao diện web chưa có form hồ sơ. API `/profile/parse` và `/recommend` đã sẵn sàng cho bước này.
