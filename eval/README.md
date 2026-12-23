# Evaluation

Run everything from the repo root with `uv run python -m eval.<module>`. Results go to `eval/out/` (jsonl files are gitignored).

| Package | What it does |
|---|---|
| `datasets/` | Datasets and the scripts that build them |
| `retrieval/` | Compare dense / sparse / hybrid search (Hit@k, Recall@5, MRR) |
| `answers/` | Full RAG pipeline on a QA set; `rescore` and `reverify` re-score saved runs without regenerating |
| `queries/` | Route and topic detection on `query_cases.jsonl` |
| `roadmap/` | Study-plan answers checked against the curriculum JSON |
| `report.py` | Merge `eval/out/*.json` into `eval/results.md` (overwrites it) |

## Datasets

| File | Rows | Source |
|---|---:|---|
| `qa.jsonl` | 148 | Hand-written from `data/normalized/`; 10 out-of-scope |
| `qa_followup.jsonl` | 12 | Hand-written multi-turn follow-ups (`history`, `expected_query`) |
| `qa_generated.jsonl` | 67 | `datasets.build_qa`: LLM questions from `data/normalized/`, key facts verbatim in the source |
| `qa_roadmap.jsonl` | 24 | `datasets.build_roadmap`: from `data/structured/` |
| `recommendation_api.jsonl` | 18 | `datasets.build_recommendation`: from `data/structured/` |
| `query_cases.jsonl` | 171 | Route/topic labels for ids in `qa.jsonl` and `qa_followup.jsonl` |

QA row fields: `id`, `function` (one of the 5 advisor functions), `goal`, `question`, `gold_urls` (front-matter `url` of the answer document), `answer` (reference), `key_facts` (must appear in the answer; `"a|b"` = either), `in_scope`.

`build_qa` keeps a generated row only if 1–3 key facts appear verbatim in both the passage and its answer, and the question names its subject (no "báo cáo này"). Rebuild with `--per-doc 4` (about 4 minutes on `qwen3.5:4b`). Skim new rows before relying on them; the filter checks grounding, not whether the question is natural.

Query labels: `route` is `rag`, `clarify` (missing subject, no history) or `small_talk`; `topic` is `career`, `market`, `course_plan`, `graduation` or `general`. Label by what the student asks for.

## Running

```bash
uv run python -m eval.retrieval.run --strategies dense,sparse,hybrid --rerank
uv run python -m eval.answers.run [--judge] [--only c01,k02] [--qa eval/datasets/qa_generated.jsonl]
uv run python -m eval.answers.rescore eval/out/answers-qdrant-ollama.jsonl
uv run python -m eval.answers.reverify [files...]
uv run python -m eval.queries.run --split dev [--live]
uv run python -m eval.roadmap.run [--limit 3]
uv run python -m eval.datasets.build_qa --per-doc 4
uv run python -m eval.report
```

`answers.run` and `roadmap.run` import `api.main`, so the same env (`NUM_CTX`, `TOP_K`, `EMBED_CPU`, `RERANK`) applies.

## Metrics

| Metric | Meaning |
|---|---|
| Hit@k, Recall@k, MRR | By document url, after merging chunks |
| `key_fact_recall` / `facts_in_context` | Share of key facts in the answer / in the context given to the LLM |
| `failure` | Missing fact absent from context → `retrieval`, else `generation` |
| `source_hit`, `cited_rate`, `invalid_citations` | Gold doc in context; answer has `[n]`; `[n]` past the source count |
| `invented_codes`, `semester_mismatch`, `name_mismatch` | Course codes checked against the 2023 catalog |
| `refusal_ok` | Out-of-scope refused, in-scope answered (`eval.common.is_refusal`) |
| `citation_precision`, `unsupported_claims` | LLM verification of each cited claim (`eval/verify_metrics.py`) |
| `faithfulness`, `correctness` | LLM judge, 1–5 (`--judge`); noisy, use for trends only |
