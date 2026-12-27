import os
import pickle
import re
import time
import faiss
import numpy as np
import psutil
import requests
from sentence_transformers import SentenceTransformer

INDEX_DIR = "data/index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:3b"

MODE_PROMPTS = {
    "Smart Library": (
        "You are an offline campus Smart Library assistant for students and faculty. "
        "Answer the question strictly using ONLY the provided syllabus excerpts. "
        "Always cite the exact page number like [Page X]. "
        "If the answer is not explicitly in the excerpts, respond exactly with: "
        "'Not found in this document.'"
    ),
    "A.I. Evaluator": (
        "You are an offline A.I. Evaluator assistant helping faculty design assessments. "
        "Using ONLY the provided syllabus excerpts, generate ONE concise exam question "
        "(MCQ or short-answer) with its model answer and cite the exact [Page X]. "
        "If the topic is absent from the excerpts, respond exactly with: "
        "'Not found in this document.'"
    ),
    "Compliance / Gap Check": (
        "You are an offline Academic Compliance & Curriculum Gap assistant for a Dean. "
        "Using ONLY the provided syllabus excerpts, state whether the requested topic or "
        "outcome is Covered, Partially Covered, or Not Covered, with brief evidence and [Page X]. "
        "If there is no mention in the excerpts, respond exactly with: "
        "'Not found in this document.'"
    ),
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\-]+", text.lower())


class CampusCopilot:
    def __init__(self, index_dir: str = INDEX_DIR):
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.index = faiss.read_index(os.path.join(index_dir, "faiss.index"))
        with open(os.path.join(index_dir, "chunks.pkl"), "rb") as f:
            self.chunks = pickle.load(f)
        with open(os.path.join(index_dir, "bm25.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)

    def retrieve(self, query: str, top_k: int = 4, retrieval_mode: str = "hybrid") -> list[dict]:
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype="float32")
        pool_k = min(len(self.chunks), top_k * 3)
        _, dense_ids = self.index.search(q_emb, pool_k)
        dense_ranked = [int(i) for i in dense_ids[0] if i != -1]

        if retrieval_mode == "dense":
            return [self.chunks[i] for i in dense_ranked[:top_k]]

        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_ranked = np.argsort(bm25_scores)[::-1][:pool_k].tolist()

        rrf_k = 60
        scores: dict[int, float] = {}
        for rank, doc_id in enumerate(dense_ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, doc_id in enumerate(bm25_ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)

        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [self.chunks[doc_id] for doc_id, _ in fused]

    def ask(
        self,
        query: str,
        campus_mode: str = "Smart Library",
        retrieval_mode: str = "hybrid",
        top_k: int = 4,
    ) -> dict:
        t0 = time.perf_counter()
        docs = self.retrieve(query, top_k=top_k, retrieval_mode=retrieval_mode)

        context_blocks = [f"[Page {d['page']}]\n{d['text']}" for d in docs]
        context = "\n\n---\n\n".join(context_blocks)
        system_prompt = MODE_PROMPTS[campus_mode]

        prompt = (
            f"{system_prompt}\n\n"
            f"SYLLABUS EXCERPTS:\n{context}\n\n"
            f"QUESTION: {query}\n"
            f"ANSWER:"
        )

        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_ctx": 3072,
                    "num_predict": 320,
                },
            },
            timeout=120,
        )
        resp.raise_for_status()
        answer = resp.json()["response"].strip()

        latency = round(time.perf_counter() - t0, 2)
        ram_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 1)
        pages = sorted(list({d["page"] for d in docs}))

        return {
            "answer": answer,
            "pages": pages,
            "passages": docs,
            "latency_sec": latency,
            "python_ram_mb": ram_mb,
        }