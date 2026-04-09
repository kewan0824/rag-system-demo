import json
import requests
from pathlib import Path
from datetime import datetime

# -----------------------------
# Config
# -----------------------------

API_URL = "http://localhost:8000/ask"
TOP_K = 5

DATASET_PATH = Path("eval/dataset/questions.json")
RESULTS_DIR = Path("eval/results")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Load dataset
# -----------------------------

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    questions = json.load(f)

print(f"Loaded {len(questions)} questions")


# -----------------------------
# Run evaluation
# -----------------------------

results = []

for q in questions:

    payload = {
        "question": q["question"],
        "top_k": TOP_K
    }

    try:
        response = requests.post(API_URL, json=payload)
        response.raise_for_status()

        data = response.json()

        result = {
            "id": q["id"],
            "doc": q["doc"],
            "type": q["type"],
            "question": q["question"],
            "answer": data.get("answer"),
            "citations": data.get("citations", [])
        }

    except Exception as e:

        result = {
            "id": q["id"],
            "doc": q["doc"],
            "type": q["type"],
            "question": q["question"],
            "answer": None,
            "error": str(e)
        }

    results.append(result)

    print(f"✓ {q['id']}")


# -----------------------------
# Save results
# -----------------------------

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

out_file = RESULTS_DIR / f"results_{timestamp}.json"

with open(out_file, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("\nEvaluation finished")
print(f"Results saved to: {out_file}")