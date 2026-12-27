# Reducate Campus Copilot (100% On-Device)

An offline, privacy-first AI assistant running entirely on a single laptop with **no paid APIs and no cloud models**. Built as a local prototype aligned with **Reducate.ai**'s campus ecosystem across three modes:

* **Smart Library:** Grounded syllabus Q&A with exact PDF page numbers and verbatim excerpts.
* **A.I. Evaluator:** Generates syllabus-grounded exam questions with model answers and page citations.
* **Compliance / Gap Check:** Flags whether a topic is covered in the approved curriculum, or refuses cleanly when absent.

---

## Deliverables Index

| Deliverable | File / Link | What It Covers |
| :--- | :--- | :--- |
| **Part A: On-Device Assistant** | [`app.py`](app.py), [`src/ingest.py`](src/ingest.py), [`src/rag.py`](src/rag.py) | Fully local `<4B` RAG app (`qwen2.5:3b` via Ollama + PyMuPDF + FAISS + BM25 + Gradio UI) over the AICTE AI & DS curriculum PDF (`data/syllabus.pdf`). |
| **Part B: Evaluation Sheet (25 Qs)** | [`eval/questions.csv`](eval/questions.csv), [`eval/results_dense.csv`](eval/results_dense.csv), [`eval/results_hybrid.csv`](eval/results_hybrid.csv), [`src/evaluate.py`](src/evaluate.py) | 10 easy, 10 hard, and 5 unanswerable test questions with model answers, latency, memory, Dense vs. Hybrid RRF comparison, and 3 worst failures. |
| **Part C: University Scoring Sheet** | [`eval/universities_scored.csv`](eval/universities_scored.csv) | Scored list of 25 private Indian universities using public **NIRF 2025 Engineering** data, weighted for a *"one flagship AI campus per state"* GTM motion. |
| **Part D: 3-Minute Demo & Pitch Video** | `[[Watch 3-Min Demo & Pitch Video]](https://drive.google.com/file/d/1BtQuXEsnbVzd18BCIvLUCXE9k6ICPPqu/view?usp=sharing)` | Live offline demo (Wi-Fi visibly turned off) + plain-language pitch to a university Vice Chancellor / CTO on why on-device AI matters. |
| **One-Page Note** | [`ONE_PAGE_NOTE.md`](ONE_PAGE_NOTE.md) | Summary of tools used, time spent, and the Week-One engineering plan with Reducate.ai. |

---

## Repository Structure

```text
reducate-campus-copilot/
├── data/
│   ├── syllabus.pdf            # AICTE Model Curriculum (B.Tech CSE - AI & DS)
│   └── index/                  # Generated locally by src/ingest.py (gitignored)
├── eval/
│   ├── questions.csv           # 25 test questions (10 easy, 10 hard, 5 unanswerable)
│   ├── results_dense.csv       # Baseline evaluation run (FAISS dense-only)
│   ├── results_hybrid.csv      # Upgraded evaluation run (FAISS + BM25 RRF)
│   └── universities_scored.csv # 25 private Indian universities scored out of 100
├── src/
│   ├── ingest.py               # Page-exact PDF chunker + FAISS/BM25 indexer
│   ├── rag.py                  # On-device RAG engine + 3 Reducate campus modes
│   └── evaluate.py             # Automated 25-question benchmark runner
├── app.py                      # Offline Gradio UI
├── ONE_PAGE_NOTE.md            # Tools used, time spent & Week-One plan
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

---

## Hardware & Stack

* **Hardware Tested:** AMD Ryzen 5 4600H | NVIDIA GTX 1650 (4 GB VRAM)
* **Local LLM:** `qwen2.5:3b` via Ollama (4-bit quantized, `2.1 GB` VRAM, `100% GPU`, `3072` context)
* **Embeddings & Retrieval:** `BAAI/bge-small-en-v1.5`, `FAISS` (dense), `rank-bm25` (lexical), Reciprocal Rank Fusion (hybrid)
* **PDF Parsing & UI:** `pymupdf` + `gradio`
* **Source Document:** AICTE Model Curriculum for UG Degree Course in CSE (AI & DS)

---

## Quick Start (< 10 Minutes)

```bash
# 1. Clone and create virtual environment
git clone https://github.com/Nischoy/reducate-campus-copilot.git
cd reducate-campus-copilot
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash (or .\.venv\Scripts\Activate.ps1 in PowerShell)

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Pull the local <4B model (requires Ollama installed)
ollama pull qwen2.5:3b

# 4. Build the PDF index (ensure data/syllabus.pdf is present)
python src/ingest.py

# 5. Launch the offline UI
python app.py
```

Open **`[http://127.0.0.1:7860](http://127.0.0.1:7860)`** in your browser. Turn **Wi-Fi off** to verify 100% offline execution.

To reproduce the Part B evaluation runs:

```bash
python -m src.evaluate dense
python -m src.evaluate hybrid
```

---

## Part B: Evaluation Summary (Dense vs. Hybrid RRF)

Controlled single-variable experiment across 25 questions ([`eval/questions.csv`](eval/questions.csv)), comparing **Dense-only (`FAISS`)** against **Hybrid RRF (`FAISS + BM25`)** with `qwen2.5:3b`:

| Metric | Dense Only (`FAISS`) | Hybrid RRF (`FAISS + BM25`) |
| :--- | :---: | :---: |
| Easy Accuracy (Q1–Q10) | **6.5 / 10** (65%) | 5.0 / 10 (50%) |
| Hard Accuracy (Q11–Q20) | 1.0 / 10 (10%) | **2.0 / 10** (20%) |
| Unanswerable Refusals (Q21–Q25) | **5 / 5** (100%) | **5 / 5** (100%) |
| Overall Accuracy (Q1–Q25) | **12.5 / 25** (50%) | 12.0 / 25 (48%) |
| Hallucinations on Unanswerables | **0 / 5** (0%) | **0 / 5** (0%) |
| Avg Response Time | **9.05 s** | 9.95 s |
| Peak Python App RAM | 569.3 MB | **568.5 MB** |
| LLM VRAM (`ollama ps`) | `2.1 GB` (100% GPU) | `2.1 GB` (100% GPU) |

### 3 Worst Failures & Next Fixes

1. **Cross-Page Table Hallucination (Hybrid Q16):** Missed PDF Page 25 and mapped Semester IV courses from Page 26 into a fabricated Semester I credit breakdown. *Next fix:* Table-aware chunking (`find_tables()`) and explicit `[SEMESTER X]` metadata prefixes.
2. **Arithmetic & Row Counting Errors on 3B Model (Q12, Q14):** Dropped the multiplier on Lecture hours (`1 + 1 + 1.5 = 3.5` instead of `5.5`) and missed courses in Semester IV. *Next fix:* Offload credit arithmetic and row sums to deterministic Python / structured JSON.
3. **Header-Only Page Pollution & Missed Pages (Q7, Q22):** Divider pages like PDF Page 6 (repeating title header only) consumed 1 of 4 retrieval slots. *Next fix:* Filter low-content pages (`len(raw) < 120`), strip repeating headers by bounding-box `y`-position, and add a lightweight cross-encoder reranker over Top-12 candidates.

---

## Part C: Target University Scoring (Top 5)

25 private Indian universities scored out of 100 using public **NIRF 2025 Engineering** data ([`eval/universities_scored.csv`](eval/universities_scored.csv)), aligned with a *"one flagship AI-enabled campus per state"* GTM motion:

* **Weights:** State Exclusivity (`25%`), Ranking Upside (`20%`), Tech Cohort Scale (`20%`), Placement Ambition (`20%`), Digital/NEP Readiness (`15%`).
* **Top 5:** Centurion University (`90`), Shoolini University (`89`), Nirma University (`88`), GITAM (`88`), Mahindra University (`87`).
