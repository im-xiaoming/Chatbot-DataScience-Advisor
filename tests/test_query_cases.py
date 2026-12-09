from collections import Counter

from eval.common import load_qa


def test_query_labels_cover_the_source_questions_and_all_branches():
    sources = load_qa() + load_qa("eval/qa_followup.jsonl")
    cases = load_qa("eval/query_cases.jsonl")
    assert Counter(c["id"] for c in cases if "question" not in c) == Counter(r["id"] for r in sources)
    assert len(set(c["id"] for c in cases)) == len(cases)
    for split in ("dev", "test"):
        subset = [c for c in cases if c["split"] == split]
        assert {c["route"] for c in subset} == {"rag", "clarify", "small_talk"}
        assert {c["topic"] for c in subset if c["route"] == "rag"} == {
            "general", "course_plan", "career", "market", "graduation"
        }
    for c in cases:
        assert c["split"] in {"dev", "test"}
        if c["route"] == "rag":
            assert all(c["must_preserve"]) and c["must_preserve"]
        else:
            assert "topic" not in c and "must_preserve" not in c
