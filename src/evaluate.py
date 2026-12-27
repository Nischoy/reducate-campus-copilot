import csv
import sys
from src.rag import CampusCopilot

QUESTIONS_CSV = "eval/questions.csv"


def run_eval(retrieval_mode: str, out_csv: str):
    copilot = CampusCopilot()
    rows = []
    with open(QUESTIONS_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for q in reader:
            res = copilot.ask(
                query=q["question"],
                campus_mode="Smart Library",
                retrieval_mode=retrieval_mode,
                top_k=4,
            )
            refused = "not found in this document" in res["answer"].lower()
            rows.append({
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected_answer": q["expected_answer"],
                "expected_pages": q["expected_pages"],
                "model_answer": res["answer"].replace("\n", " "),
                "retrieved_pages": ",".join(map(str, res["pages"])),
                "latency_sec": res["latency_sec"],
                "python_ram_mb": res["python_ram_mb"],
                "auto_refused": refused,
                "score_manual_0_0.5_1": "",
                "hallucinated_manual_Y_N": "",
            })
            print(f"[{retrieval_mode}] Q{q['id']} ({q['category']}) - {res['latency_sec']}s")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    avg_lat = round(sum(r["latency_sec"] for r in rows) / len(rows), 2)
    max_ram = max(r["python_ram_mb"] for r in rows)
    print(f"\nSaved {out_csv} | Avg latency: {avg_lat}s | Peak Python RAM: {max_ram} MB")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dense"
    out = f"eval/results_{mode}.csv"
    run_eval(mode, out)