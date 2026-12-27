# Submission Note: Tools, Time Spent & Week-One Plan
**Role:** AI and Data Science Intern — Reducate.ai  
**Project:** Reducate Campus Copilot (100% On-Device)  
**Hardware:** AMD Ryzen 5 4600H | NVIDIA GTX 1650 (4 GB VRAM) | Windows + VS Code (Git Bash)

---

## 1. Tools Used
- **Local LLM & Runtime:** `qwen2.5:3b` (4-bit quantized, `2.1 GB` VRAM, `100% GPU`) served locally via **Ollama** (`http://localhost:11434`). Zero paid APIs or cloud models.
- **Document Parsing & Indexing:** **PyMuPDF (`pymupdf`)** for page-exact extraction, **`BAAI/bge-small-en-v1.5`** (`sentence-transformers`) for dense embeddings, **FAISS** for vector search, and **`rank-bm25`** for lexical retrieval combined via **Reciprocal Rank Fusion (RRF)**.
- **App & Evaluation:** **Gradio** for the three-mode offline UI (**Smart Library**, **A.I. Evaluator**, **Compliance / Gap Check**), **`psutil`** and **`ollama ps`** for memory profiling, and Python CSV logging for the 25-question Dense vs. Hybrid benchmark.
- **Data & Research:** **AICTE Model Curriculum for UG Degree in CSE (AI&DS)** (Part A/B) and public **NIRF 2025 Engineering** rankings (Part C).
- **Development Workflow:** **VS Code** (Python & Rainbow CSV extensions), **Git / GitHub**, and AI-assisted drafting for boilerplate code scaffolding, CSV formatting, and script editing—with all benchmark runs, outputs, and scores executed and verified locally on my machine.

---

## 2. Time Spent *(Update with your exact hours)*
| Phase | Focus | Approx. Time |
| :--- | :--- | :---: |
| Setup & Architecture | Ollama + `qwen2.5:3b`, Python venv, Git Bash setup, repo skeleton | ~1.0 hr |
| Part A: Build | Ingestion pipeline (`ingest.py`), Dual-index RAG (`rag.py`), 3-mode Gradio UI (`app.py`) | ~2.0 hrs |
| Part B: Measure | 25-question eval set, Dense vs. Hybrid runs, scoring, failure analysis | ~1.5 hrs |
| Part C: Data | 25 private Indian universities scoring sheet (NIRF 2025 public data) & rubric | ~1.0 hr |
| Part D: Pitch & Docs | 3-minute offline demo video, `README.md`, and this one-page note | ~1.0 hr |
| **Total** | | **~6.5 hrs** |

---

## 3. What I Would Build in Week One With Reducate.ai
Directly addressing the **3 failures** uncovered in my Part B evaluation (`12.5/25` Dense, `12.0/25` Hybrid, `0/5` hallucinations on unanswerables):

1. **Days 1–2 — Table-Aware Ingestion & Header Stripping (Fixes Failures #1 & #3):**  
   Replace raw page-text chunking with table-aware extraction (`pymupdf` `find_tables()` / structured Markdown tables) and automatic header/footer removal by bounding-box `y`-position. This stops repeating title-only divider pages (like PDF Page 6) from wasting context slots and prevents cross-page mix-ups like Hybrid Q16.
2. **Days 3–4 — Deterministic Credit/Numeric Helper + Lightweight Reranker (Fixes Failure #2):**  
   Small `<4B` models struggle with arithmetic (`L:3, T:1, P:3` → calculated `3.5` instead of `5.5` on Q12) and counting rows across tables (Q14). I would extract course credit tables into clean JSON so Python handles sums/filters deterministically, and add a compact reranker over the Top-12 retrieved chunks before passing Top-4 to the LLM.
3. **Day 5 — Internal Pilot Prototype for a Target Campus:**  
   Package the hardened pipeline with a simple 1-command installer and syllabus-eval harness so Reducate's sales and product team can run **offline, privacy-first demos** of **Smart Library**, **A.I. Evaluator**, and **Anvii** directly with Deans and Vice Chancellors at top-scoring prospects (e.g., Centurion University, Shoolini University, Nirma University, GITAM, Mahindra University).