import asyncio
import json
from types import SimpleNamespace

from rag.verification import split_context, verify_answer
from rag.verification.verify import split_sentences

ANSWER = ("### Học phí\n\nHọc phí là 17,8 triệu [1]. Thực tập 60 giờ [2]. Trường có 5 cơ sở.\n\n"
          "| Mã | Môn |\n|---|---|\n| 2101405 | Kỹ thuật lập trình [1] |\n\n- Vui lòng hỏi phòng Đào tạo. [1]")
SOURCES = ["[1] Học phí\nHọc phí 17,8 triệu đồng. Môn 2101405 Kỹ thuật lập trình.", "[2] Thực tập\nThực tập 45 giờ."]


class JudgeLLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    async def ainvoke(self, messages):
        self.prompts.append(messages[-1][1])
        return SimpleNamespace(content=self.reply)


def test_split_sentences():
    assert split_sentences(ANSWER) == ["Học phí là 17,8 triệu [1].", "Thực tập 60 giờ [2].", "Trường có 5 cơ sở.",
                                       "2101405 | Kỹ thuật lập trình [1]", "Vui lòng hỏi phòng Đào tạo. [1]"]


def test_report_from_llm_verdicts():
    reply = "<think>x</think>" + json.dumps({"claims": [
        {"id": 1, "status": "supported", "wrong": [], "reason": "", "evidence": "Học phí 17,8 triệu đồng."},
        {"id": 2, "status": "unsupported", "wrong": ["60 giờ", "không có trong câu"], "reason": "nguồn ghi 45 giờ",
         "evidence": "câu bịa"},
        {"id": 4, "status": "meta", "wrong": [], "reason": "", "evidence": ""},
        {"id": 9, "status": "supported", "wrong": [], "reason": "", "evidence": ""},   # no such sentence: dropped
    ]}, ensure_ascii=False)
    llm = JudgeLLM(reply)
    v = asyncio.run(verify_answer(llm, ANSWER, SOURCES))
    # sentence 3 has no [n] (not sent), sentence "2101405 ..." is id 3 and got no verdict
    assert [c["status"] for c in v["claims"]] == ["supported", "unsupported", "uncited", "partial", "meta"]
    assert v["claims"][0]["evidence"] == {"1": "Học phí 17,8 triệu đồng."}
    assert v["claims"][1]["evidence"] == {} and v["claims"][1]["wrong"] == ["60 giờ"]
    assert v["citations"]["citation_precision"] == round(1 / 3, 3) and v["citations"]["uncited_claims"] == 1
    assert v["ok"] is False and v["checker"] == "llm"
    assert "Trường có 5 cơ sở" not in llm.prompts[0] and "3. 2101405 | Kỹ thuật lập trình [1]" in llm.prompts[0]


def test_only_cited_sources_are_sent():
    llm = JudgeLLM('{"claims": []}')
    asyncio.run(verify_answer(llm, "Học phí 17,8 triệu [1].", SOURCES))
    assert "[1] Học phí" in llm.prompts[0] and "[2] Thực tập" not in llm.prompts[0]


def test_nothing_cited_needs_no_llm():
    llm = JudgeLLM("không dùng")
    v = asyncio.run(verify_answer(llm, "Chào bạn! Mình có thể giúp gì?", SOURCES))
    assert llm.prompts == [] and v["ok"] is True and {c["status"] for c in v["claims"]} == {"uncited"}


def test_bad_llm_reply_skips_check():
    assert asyncio.run(verify_answer(JudgeLLM("không phải JSON"), ANSWER, SOURCES)) is None


def test_split_context():
    ctx = "Hỏi gì đó\n\nNGỮ CẢNH:\n[1] A\nnội dung [2] trong chunk\n\n[2] B\nxyz\n\nCÂU HỎI: q"
    assert split_context(ctx) == ["[1] A\nnội dung [2] trong chunk", "[2] B\nxyz"]
