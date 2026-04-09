import json
import csv
from pathlib import Path

# RESULT_FILE = Path("eval/results/results_20260307_164552.json")
BASE_DIR = Path(__file__).resolve().parent
RESULT_FILE = BASE_DIR / "results" / "results_20260309_050849.json"
# OUT_CSV = Path("eval/results/manual_review.csv")
OUT_CSV = BASE_DIR / "results" / "manual_review.csv"

with open(RESULT_FILE, "r", encoding="utf-8") as f:
    results = json.load(f)

rows = []
for r in results:
    answer = r.get("answer", "") or ""
    citations = r.get("citations", [])

    row = {
        "id": r.get("id"),
        "doc": r.get("doc"),
        "type": r.get("type"),
        "question": r.get("question"),
        "answer": answer,
        "num_citations": len(citations),
        "citation_sources": "; ".join(
            f"{c.get('source_id')}:{c.get('chunk_id')}" for c in citations
        ),
        "contains_idk": int("i don't know" in answer.lower() or "i do not know" in answer.lower()),

        # manual columns
        "expected_behavior": "",
        "answer_correct": "",
        "citation_ok": "",
        "hallucination": "",
        "notes": "",
    }
    rows.append(row)

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved review sheet to: {OUT_CSV}")
print(f"Total rows: {len(rows)}")