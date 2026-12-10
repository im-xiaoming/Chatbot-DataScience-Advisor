"""Chạy thử giao diện thật (Chromium headless) với API đang chạy: đăng ký tài khoản thử, hỏi 4 câu, chụp ảnh.

Cần máy chủ đã chạy sẵn (không tự bật / tắt, không đụng Qdrant ngoài việc API tự tìm kiếm):
  EMBED_CPU=1 uv run uvicorn api.main:app --host 127.0.0.1 --port 8080
Rồi:
  uv run --with playwright python -m eval.ui_e2e_check http://127.0.0.1:8080 eval/out/kiem_chung/screenshots

Với mỗi câu: chờ sự kiện done (hiện nút phản hồi), chụp ảnh cả tin nhắn (q<i>.png); nếu câu trả lời có nút [n] thì bấm
nút đầu tiên có câu bằng chứng và chụp thẻ nguồn được tô (q<i>_bang_chung.png). Ghi console.json: lỗi JS (pageerror),
console.error / warning, và tóm tắt kiểm chứng (số span gạch chân, số được tô) của từng câu.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from secrets import token_urlsafe
from typing import Any

from playwright.sync_api import Page, sync_playwright

QUESTIONS = [
    "Lương Data Engineer 0-2 năm theo ITviec?",
    "Thời tiết TP.HCM ngày mai thế nào?",
    "Học kỳ 2 học những môn gì?",
    "Hạn đóng học phí học kỳ 2 năm học 2026-2027 đợt 1 là khi nào?",
]
ANSWER_TIMEOUT_MS = 240_000


def register(page: Page, base: str) -> str:
    """Đăng ký một tài khoản thử mới (tên theo thời gian) qua form của giao diện; trả tên đăng nhập."""
    user = f"test_kc_{int(time.time())}"
    generated_password = token_urlsafe(24)
    page.goto(base)
    page.wait_for_selector("#auth:not([hidden])", timeout=15_000)
    page.click("#auth [data-tab=register][role=tab]")
    page.fill("#authForm [name=display_name]", "Tài khoản thử kiểm chứng")
    page.fill("#authForm [name=username]", user)
    page.fill("#authForm [name=password]", generated_password)
    page.fill("#authForm [name=password2]", generated_password)
    page.click("#authSubmit")
    page.wait_for_selector("#auth", state="hidden", timeout=15_000)
    return user


def ask(page: Page, i: int, question: str, out: Path) -> dict[str, Any]:
    """Gửi một câu, chờ xong, chụp ảnh; bấm [n] đầu tiên có bằng chứng và chụp thẻ nguồn."""
    n_before = page.locator(".msg.bot").count()
    page.fill("#input", question)
    page.keyboard.press("Enter")
    page.wait_for_function(f"document.querySelectorAll('.msg.bot').length > {n_before}", timeout=15_000)
    bot = page.locator(".msg.bot").last
    bot.locator(".actions:not([hidden])").wait_for(timeout=ANSWER_TIMEOUT_MS)
    page.wait_for_timeout(500)
    info = bot.evaluate("""(el) => {
      const md = el.querySelector('.md');
      return {
        answer: md.innerText.slice(0, 1500),
        cites: md.querySelectorAll('.cite').length,
        claim_spans: [...md.querySelectorAll('.v-claim')].map((s) => s.textContent),
        block_underlined: md.querySelectorAll('p.unsupported, li.unsupported, tr.unsupported').length,
        numbers_bad: [...md.querySelectorAll('.v-num.bad')].map((s) => s.textContent),
        numbers_role: [...md.querySelectorAll('.v-num.role')].map((s) => s.textContent),
        warn: [...md.querySelectorAll('.warn-box, .verify-note')].map((x) => x.innerText),
        n_sources: el.querySelectorAll('.src').length,
      };
    }""")
    bot.scroll_into_view_if_needed()
    bot.screenshot(path=str(out / f"q{i}.png"))
    info["evidence"] = None
    cites = bot.locator(".md .cite")
    for k in range(min(cites.count(), 8)):
        cites.nth(k).click()
        page.wait_for_timeout(900)
        n = cites.nth(k).get_attribute("data-n")
        box = bot.locator(f'.src[data-n="{n}"]')
        if box.locator(".ev:not([hidden]) mark").count():
            info["evidence"] = {"n": n, "mark": box.locator(".ev mark").inner_text()[:300]}
            box.screenshot(path=str(out / f"q{i}_bang_chung.png"))
            break
    if info["evidence"] is None and cites.count():
        cites.first.click()
        page.wait_for_timeout(900)
        n = cites.first.get_attribute("data-n")
        bot.locator(f'.src[data-n="{n}"]').screenshot(path=str(out / f"q{i}_bang_chung.png"))
        info["evidence"] = {"n": n, "mark": None}
    return info


def main() -> None:
    base, out = sys.argv[1].rstrip("/"), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    log: dict[str, Any] = {"page_errors": [], "console": [], "questions": []}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.on("pageerror", lambda e: log["page_errors"].append(str(e)))
        page.on("console", lambda m: log["console"].append(f"{m.type}: {m.text}") if m.type in ("error", "warning")
                else None)
        log["user"] = register(page, base)
        for i, q in enumerate(QUESTIONS, 1):
            t0 = time.time()
            try:
                info = ask(page, i, q, out)
            except Exception as e:  # ghi lại rồi chạy câu sau
                info = {"error": repr(e)}
                page.screenshot(path=str(out / f"q{i}_loi.png"), full_page=True)
            log["questions"].append({"q": q, "seconds": round(time.time() - t0, 1), **info})
            print(i, q, json.dumps({k: v for k, v in info.items() if k != "answer"}, ensure_ascii=False), flush=True)
        page.screenshot(path=str(out / "toan_trang.png"), full_page=False)
        browser.close()
    (out / "console.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print("page_errors:", log["page_errors"])
    print("console:", log["console"])


if __name__ == "__main__":
    main()
