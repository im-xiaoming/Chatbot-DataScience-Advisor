"""Dựng bộ đề lộ trình eval/qa_roadmap.jsonl từ kế hoạch đào tạo JSON (không viết tay mã môn để tránh sai).

Chạy: uv run python -m eval.build_qa_roadmap      (ghi đè eval/qa_roadmap.jsonl, kết quả giống nhau mỗi lần)

Tổ hợp: 4 nghề x 2 khoá x 3 phạm vi học kỳ = 24 câu; mỗi (nghề, khoá) lấy 3 phạm vi khác nhau xoay vòng
trong SCOPES để đủ các kiểu hỏi ("học kỳ 5–8", "năm 3", "kỳ tiếp theo sau HK4"...).

Trường của mỗi câu:
  must_include     mã các môn BẮT BUỘC của các học kỳ được hỏi (kế hoạch JSON đúng khoá)
  should_include   chỉ khoá 2023: môn mà tài liệu "Gợi ý liên hệ học phần ... kỹ năng nghề 2023" gợi ý cho nghề đó,
                   thuộc các học kỳ được hỏi (kể cả môn bắt buộc); khoá 2026 không có tài liệu gợi ý -> []
  must_not_include mã môn của khoá kia mà khoá này không có, thuộc cùng các học kỳ được hỏi (dấu hiệu lẫn khoá),
                   cộng môn bắt buộc của học kỳ liền trước / liền sau phạm vi (dấu hiệu lẫn học kỳ)
  gold_urls        url tài liệu kế hoạch đào tạo của khoá (2023 cũng là url tài liệu gợi ý nghề)
"""
from __future__ import annotations

import json
from pathlib import Path

from rag.verification.plan import load_plan, other_cohort

OUT = Path("eval/qa_roadmap.jsonl")
GOALS = ["Data Analyst", "Data Scientist", "Data Engineer", "Machine Learning Engineer"]
COHORTS = ["2023", "2026"]
URLS = {"2023": "https://fit.iuh.edu.vn/upload/files/Chuong%20trinh%20khung%20_%202023(1).pdf",
        "2026": "https://ctdt.iuh.edu.vn/"}
COHORT_TEXT = {"2023": "khóa 2023", "2026": "khóa 2026 (K22, bản 163 tín chỉ)"}
# (semesters, cách hỏi): {k} = khoá, {g} = nghề
SCOPES = [
    ([5, 6, 7, 8], "Mình là sinh viên ngành Khoa học dữ liệu {k}, muốn làm {g}. Hãy lập lộ trình các môn từ học kỳ 5 "
                   "đến học kỳ 8, ghi rõ mã môn theo từng học kỳ."),
    ([5, 6], "Em học ngành Khoa học dữ liệu {k}, định hướng {g}. Năm 3 (học kỳ 5 và 6) em nên học những môn nào? "
             "Liệt kê theo học kỳ kèm mã môn."),
    ([5], "Mình vừa học xong học kỳ 4 ngành Khoa học dữ liệu {k}, mục tiêu là {g}. Kỳ tiếp theo mình nên đăng ký "
          "những môn nào (kể cả môn tự chọn), ghi mã môn?"),
    ([6, 7], "Sinh viên Khoa học dữ liệu {k} theo hướng {g} thì học kỳ 6 và học kỳ 7 nên học những môn gì? "
             "Cho mình lộ trình có mã môn."),
    ([7, 8], "Năm 4 (học kỳ 7, 8) ngành Khoa học dữ liệu {k}, mình muốn thành {g}: nên chọn những môn nào? "
             "Ghi mã môn theo từng học kỳ."),
    ([4], "Mình sắp vào học kỳ 4 ngành Khoa học dữ liệu {k} và muốn làm {g}. Học kỳ 4 nên học những môn nào, "
          "chọn môn tự chọn nào? Ghi mã môn."),
]
# Tài liệu data/normalized/career_role/iuh-khdl-goi-y-lien-he-mon-hoc-ky-nang-nghe-2023.md (chép mã theo từng mục)
CAREER_2023 = {
    "Data Analyst": ["2101436", "2101678", "2101683"],
    "Data Engineer": ["2101436", "2101683", "2101861", "2101724"],
    "Data Scientist": ["2101864", "2101631", "2101650"],
    "Machine Learning Engineer": ["2101631", "2101650"],
}


def build() -> list[dict]:
    rows = []
    n = 0
    for gi, goal in enumerate(GOALS):
        for ci, cohort in enumerate(COHORTS):
            plan, other = load_plan(cohort), load_plan(other_cohort(cohort))
            for j in range(3):
                sems, tpl = SCOPES[(5 - gi + ci + 2 * j) % len(SCOPES)]  # mỗi khoá đủ 6 kiểu phạm vi
                n += 1
                must = [c for s in sems for c in plan.required_in(s)]
                should = ([c for c in CAREER_2023[goal] if c in plan.courses and plan.courses[c].semester in sems]
                          if cohort == "2023" else [])
                cross = [c.code for c in other.courses.values() if c.semester in sems and c.code not in plan.courses]
                near = [c for s in (min(sems) - 1, max(sems) + 1) if s in plan.semester_credits and s < plan.last_semester
                        for c in plan.required_in(s) if c not in must]
                rows.append({
                    "id": f"r{n:02d}", "function": "Lộ trình học tập",
                    "question": tpl.format(k=COHORT_TEXT[cohort], g=goal),
                    "goal": goal, "cohort": cohort, "semesters": sems,
                    "must_include": must, "should_include": should, "must_not_include": cross + near,
                    "gold_urls": [URLS[cohort]], "in_scope": True,
                })
    return rows


def main() -> None:
    rows = build()
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"Đã ghi {len(rows)} câu vào {OUT}")


if __name__ == "__main__":
    main()
