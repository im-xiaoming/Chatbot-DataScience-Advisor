"""Build API evaluation cases directly from the source curriculum JSON files.

Run from the repository root:
    python -m eval.build_recommendation_dataset

Each case represents a student who completed the required courses in earlier
semesters and is asking for a plan for the selected semester. Course facts and
expected codes are copied from data/structured, never hand-authored here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "structured"
OUTPUT = ROOT / "eval" / "recommendation_api.jsonl"


def build_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for source_path in sorted(SOURCE_DIR.glob("*.json")):
        program = json.loads(source_path.read_text(encoding="utf-8"))
        if not isinstance(program, dict) or "doc_id" not in program or "semesters" not in program:
            continue
        completed_required: list[str] = []
        for semester in sorted(program["semesters"], key=lambda row: row["semester"]):
            current = int(semester["semester"])
            required_codes = sorted(
                course["course_code"]
                for course in semester["courses"]
                if course.get("type") == "required"
            )
            cases.append({
                "id": f"{program['cohort']}-semester-{current}",
                "source": {
                    "file": source_path.relative_to(ROOT).as_posix(),
                    "program_id": program["doc_id"],
                    "semester": current,
                },
                "request": {
                    "program_id": program["doc_id"],
                    "profile": {
                        "completed_course_codes": sorted(completed_required),
                        "current_semester": current,
                        "target_role": None,
                        "max_credits": None,
                    },
                },
                "expected": {
                    "program_id": program["doc_id"],
                    "cohort": str(program["cohort"]),
                    "required_course_codes": required_codes,
                    "source_required": True,
                    "must_not_recommend_completed": True,
                    "must_respect_dependencies": True,
                },
            })
            completed_required.extend(required_codes)
    return cases


def main() -> None:
    cases = build_cases()
    OUTPUT.write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases),
        encoding="utf-8",
    )
    print(f"Wrote {len(cases)} source-derived cases to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
