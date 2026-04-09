import csv
from pathlib import Path

# CSV_PATH = Path("eval/results/manual_review.csv")
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH =  BASE_DIR / "results" / "manual_review.csv"

rows = []
with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

total = len(rows)

unanswerable_total = 0
unanswerable_refused = 0
unanswerable_hallucinated = 0

citation_count = 0

cross_doc_total = 0
cross_doc_contaminated = 0

for row in rows:
    qtype = (row.get("type") or "").strip()
    doc = (row.get("doc") or "").strip()
    contains_idk = str(row.get("contains_idk", "")).strip()
    citation_sources = (row.get("citation_sources") or "").strip()
    num_citations = int(row.get("num_citations") or 0)

    # 1) citation rate
    if num_citations > 0:
        citation_count += 1

    # 2) unanswerable evaluation
    if qtype == "unanswerable":
        unanswerable_total += 1
        if contains_idk == "1":
            unanswerable_refused += 1
        else:
            unanswerable_hallucinated += 1

    # 3) cross-document contamination
    # only check single-doc questions, not cross-document / none
    if doc not in ("cross_document", "none", ""):
        cross_doc_total += 1

        expected_key = None
        if doc == "apple_10k":
            expected_key = "apple"
        elif doc == "microsoft_services_agreement":
            expected_key = "microsoft"
        elif doc == "carpenter_case":
            expected_key = "phone location privacy"

        contaminated = False
        if citation_sources:
            parts = [p.strip().lower() for p in citation_sources.split(";") if p.strip()]
            for p in parts:
                if expected_key and expected_key not in p:
                    contaminated = True
                    break

        if contaminated:
            cross_doc_contaminated += 1

citation_rate = citation_count / total if total else 0.0
refusal_accuracy = (
    unanswerable_refused / unanswerable_total if unanswerable_total else 0.0
)
hallucination_rate = (
    unanswerable_hallucinated / unanswerable_total if unanswerable_total else 0.0
)
cross_doc_contamination_rate = (
    cross_doc_contaminated / cross_doc_total if cross_doc_total else 0.0
)

print("==== RAG Baseline Metrics ====")
print(f"Total questions: {total}")
print()
print(f"Citation rate: {citation_rate:.2%}")
print(f"Refusal accuracy (unanswerable): {refusal_accuracy:.2%}")
print(f"Hallucination rate (unanswerable): {hallucination_rate:.2%}")
print(f"Cross-document contamination rate: {cross_doc_contamination_rate:.2%}")