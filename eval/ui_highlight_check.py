"""Kiểm tra offline phần gạch chân / tô số của giao diện (frontend/app.js, applyVerification) trên Chromium headless.

Mở frontend/index.html bằng file://, gọi fillBot với một câu trả lời giả có verification (mệnh đề unsupported trong
đoạn văn và dòng bảng, số unsupported / wrong_citation / role_mismatch / supported_nearby), in các span đã bọc và lỗi
JS, chụp ảnh tin nhắn. Không cần máy chủ, không gọi LLM. Cần Playwright (không có trong dependency của dự án):

  uv run --with playwright python -m eval.ui_highlight_check . eval/out/kiem_chung/screenshots/h_offline.png
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
ANSWER = (
    "### Tuyển sinh\n\n"
    "* **Thời gian nộp hồ sơ:** Từ ngày 16/04/2026 đến ngày 20/04/2026 [1].\n"
    "* **Số lượng chỗ:** 350 chỗ [1].\n\n"
    "Học phí là **17,8 triệu** đồng mỗi học kỳ [2]. Trường còn có học bổng toàn phần cho mọi sinh viên năm nhất [2].\n\n"
    "Chưa có thông tin về học phí năm 2027 trong ngữ cảnh này; vui lòng hỏi phòng Đào tạo [1].\n\n"
    "| Mốc | Nội dung |\n|---|---|\n| 07/12/2026 | Thi học kỳ I [3] |\n"
)
V = {
    "claims": [
        {"text": "Chưa có thông tin về học phí năm 2027 trong ngữ cảnh này; vui lòng hỏi phòng Đào tạo [1].",
         "citations": [1], "status": "meta", "reason": "câu từ chối / hướng dẫn liên hệ", "evidence": {}},
        {"text": "Trường còn có học bổng toàn phần cho mọi sinh viên năm nhất [2].", "citations": [2],
         "status": "unsupported", "reason": "chỉ phủ 10% từ khoá", "evidence": {"2": "Học phí năm học 2026-2027 là 17.800.000 VND"}},
        {"text": "07/12/2026 | Thi học kỳ I [3]", "citations": [3], "status": "unsupported",
         "reason": "không thấy 07/12/2026", "evidence": {"3": "Lịch thi"}},
        {"text": "Một mệnh đề không có trong câu trả lời nhưng khớp khối nào đó? Không.", "citations": [1],
         "status": "unsupported", "reason": "x", "evidence": {}},
    ],
    "facts": [
        {"text": "2027", "kind": "number", "cited": [1], "found_in": [], "status": "unsupported",
         "sentence": "Chưa có thông tin về học phí năm 2027 trong ngữ cảnh này; vui lòng hỏi phòng Đào tạo [1]."},
        {"text": "16/04/2026", "kind": "date", "sentence": "* **Thời gian nộp hồ sơ:** Từ ngày 16/04/2026 đến ngày 20/04/2026 [1].",
         "cited": [1], "found_in": [1], "status": "role_mismatch",
         "role": {"answer": "Thời gian nộp hồ sơ: Từ ngày 16/04/2026 đến ngày", "answer_roles": ["bat_dau", "ho_so"],
                  "source": ["[1] (ban hành 16/04/2026 )"], "source_roles": ["ban_hanh"]}},
        {"text": "20/04/2026", "kind": "date", "sentence": "* **Thời gian nộp hồ sơ:** Từ ngày 16/04/2026 đến ngày 20/04/2026 [1].",
         "cited": [1], "found_in": [], "status": "unsupported"},
        {"text": "350", "kind": "number", "sentence": "* **Số lượng chỗ:** 350 chỗ [1].", "cited": [1], "found_in": [2],
         "status": "wrong_citation"},
        {"text": "17,8 triệu", "kind": "money", "sentence": "Học phí là **17,8 triệu** đồng mỗi học kỳ [2].", "cited": [2],
         "found_in": [2], "status": "supported_nearby"},
        {"text": "07/12/2026", "kind": "date", "sentence": "| 07/12/2026 | Thi học kỳ I [3] |", "cited": [3], "found_in": [],
         "status": "unsupported"},
    ],
    "counts": {},
}

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("**/health", lambda r: r.fulfill(status=200, body=json.dumps({"auth_required": False})))
    page.goto((ROOT / "frontend/index.html").as_uri())
    res = page.evaluate("""([answer, v]) => {
      const el = botEl(); document.getElementById('thread').appendChild(el);
      fillBot(el, {content: answer, sources: [], verification: v}, false);
      const md = el.querySelector('.md');
      return {
        claims: [...md.querySelectorAll('.v-claim')].map((s) => s.textContent),
        blockUnsup: [...md.querySelectorAll('p.unsupported, li.unsupported, tr.unsupported')].map((x) => x.textContent.trim()),
        bad: [...md.querySelectorAll('.v-num.bad')].map((s) => s.textContent),
        role: [...md.querySelectorAll('.v-num.role')].map((s) => [s.textContent, s.title]),
        text: md.querySelector('p:nth-of-type(1)')?.textContent,
        cites: md.querySelectorAll('.cite').length,
        note: md.querySelector('.verify-note')?.textContent,
      };
    }""", [ANSWER, V])
    page.evaluate("document.querySelectorAll('[id^=auth], .auth').forEach((x) => x.remove())")
    page.locator(".msg.bot").last.screenshot(path=str(OUT))
    b.close()
print(json.dumps(res, ensure_ascii=False, indent=1))
print("page errors:", errors)
