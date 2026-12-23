from types import SimpleNamespace

from eval.datasets import build_qa

PASSAGE = "## Học bổng\n\nSinh viên đạt điểm rèn luyện từ 80 trở lên được xét học bổng loại A bằng 120% học phí. " * 5


def test_split_doc_reads_front_matter_and_drops_short_sections():
    meta, passages = build_qa.split_doc(f"---\ntitle: HB\nurl: 'https://x'\n---\n# HB\n\nngắn\n\n{PASSAGE}")
    assert meta == {"title": "HB", "url": "https://x"}
    assert len(passages) == 1 and passages[0].startswith("## Học bổng")


def test_parse_row_keeps_only_verbatim_key_facts():
    ok = '```json\n{"question": "Loại A bao nhiêu?", "answer": "120% học phí, từ 80 điểm", "key_facts": ["120% học phí", "từ 80"]}\n```'
    assert build_qa.parse_row(ok, PASSAGE)["key_facts"] == ["120% học phí", "từ 80"]
    assert build_qa.parse_row('{"question": "Q", "key_facts": ["150% học phí"]}', PASSAGE) is None
    assert build_qa.parse_row('{"question": "Q", "key_facts": []}', PASSAGE) is None
    assert build_qa.parse_row("không phải JSON", PASSAGE) is None
    assert build_qa.parse_row('{"question": "Q", "answer": "#1", "key_facts": ["#1"]}', "## #1 " + PASSAGE) is None
    assert build_qa.parse_row('{"question": "Q", "answer": "khác", "key_facts": ["120%"]}', PASSAGE) is None
    assert build_qa.parse_row('{"question": "Báo cáo này nói gì?", "answer": "120%", "key_facts": ["120%"]}', PASSAGE) is None


async def test_build_writes_qa_rows(tmp_path, monkeypatch):
    (tmp_path / "scholarship").mkdir()
    (tmp_path / "scholarship" / "hb.md").write_text(
        f"---\ntitle: HB\nurl: https://x\ncategory: scholarship_tuition\ndoc_id: hb\n---\n{PASSAGE}", encoding="utf-8")
    monkeypatch.setattr(build_qa, "DOCS", tmp_path)

    class LLM:
        async def ainvoke(self, messages):
            return SimpleNamespace(content='{"question": "Loại A bao nhiêu?", "answer": "120%", "key_facts": ["120%"]}')

    rows = await build_qa.build(LLM(), per_doc=2)
    assert rows == [{"id": "q-hb-0", "function": "Hỏi đáp ngành học", "goal": None, "question": "Loại A bao nhiêu?",
                     "gold_urls": ["https://x"], "answer": "120%", "key_facts": ["120%"], "in_scope": True}]
