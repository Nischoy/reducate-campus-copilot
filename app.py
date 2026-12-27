import gradio as gr
from src.rag import CampusCopilot, MODE_PROMPTS, LLM_MODEL

copilot = CampusCopilot()


def run_query(question, campus_mode, retrieval_mode, top_k):
    if not question.strip():
        return "Enter a question.", "", "No metrics yet."

    result = copilot.ask(
        query=question,
        campus_mode=campus_mode,
        retrieval_mode=retrieval_mode,
        top_k=int(top_k),
    )

    citations_md = ""
    for d in result["passages"]:
        snippet = d["text"][:550] + ("..." if len(d["text"]) > 550 else "")
        citations_md += f"**Page {d['page']}**\n> {snippet}\n\n"

    metrics_md = (
        f"**Model:** `{LLM_MODEL}` (local via Ollama) | "
        f"**Retrieval:** `{retrieval_mode}` | "
        f"**Cited Pages:** {result['pages']} | "
        f"**Latency:** `{result['latency_sec']}s` | "
        f"**App RAM:** `{result['python_ram_mb']} MB`"
    )
    return result["answer"], citations_md, metrics_md


with gr.Blocks(title="Reducate Campus Copilot (Offline)") as demo:
    gr.Markdown(
        "# Reducate Campus Copilot — 100% On-Device\n"
        "Runs fully offline with zero cloud APIs. "
        "Switch modes to preview **Smart Library**, **A.I. Evaluator**, and **Compliance / Gap Check**."
    )

    with gr.Row():
        campus_mode = gr.Radio(
            list(MODE_PROMPTS.keys()),
            value="Smart Library",
            label="Campus Mode",
        )
        retrieval_mode = gr.Radio(
            ["hybrid", "dense"],
            value="hybrid",
            label="Retrieval Method (Part B Toggle)",
        )
        top_k = gr.Slider(2, 6, value=4, step=1, label="Top-K Passages")

    question = gr.Textbox(
        label="Ask the Syllabus",
        placeholder="e.g., How many credits are assigned to Machine Learning in Semester V?",
        lines=2,
    )
    submit_btn = gr.Button("Run Offline Query", variant="primary")

    answer_out = gr.Markdown(label="Grounded Answer")
    metrics_out = gr.Markdown(label="System Metrics")
    citations_out = gr.Markdown(label="Source Pages & Verbatim Passages")

    submit_btn.click(
        run_query,
        inputs=[question, campus_mode, retrieval_mode, top_k],
        outputs=[answer_out, citations_out, metrics_out],
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)