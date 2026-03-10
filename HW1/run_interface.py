import argparse
from pathlib import Path

import pandas as pd
import gradio as gr

from rag import initialize_rag, rag_stream


def chat_fn(message, history):
    """CHAT FUNCTION (manual mode)"""
    for step in rag_stream(
        message,
        model,
        tokenizer,
        retriever
    ):
        yield step["answer"], step["context"]



def auto_run_chat_fn(history):
    """AUTO MODE"""
    history = history or []

    df = pd.read_excel(
        args.xlsx,
        dtype={"question": str, "answer": str}
    )

    for idx, row in df.iterrows():

        q = row["question"]

        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": ""})

        yield history, ""

        answer = ""
        context = ""

        for step in rag_stream(q, model, tokenizer, retriever):
            answer = step["answer"]
            context = step["context"]

            history[-1]["content"] = answer

            yield history, context

        df.loc[idx, "answer"] = answer
        save_path = Path(args.xlsx).parent / "test_set_answered.xlsx"
        df.to_excel(save_path, index=False)


def run_manual():
    """MANUAL UI"""
    with gr.Blocks() as demo:

        gr.Markdown("# 🤖 RAG Ассистент по развитию ИИ в РФ")

        chatbot = gr.ChatInterface(
            fn=chat_fn,
            additional_outputs=[
                context_box := gr.Textbox(
                    label="📚 Контекст",
                    lines=20,
                    interactive=False
                )
            ]
        )

    demo.launch()


def run_auto():
    """AUTO UI"""
    with gr.Blocks() as demo:

        gr.Markdown("# 🤖 Автоматическое тестирование RAG")

        chatbot = gr.Chatbot(height=500)
        context_box = gr.Textbox(label="📚 Контекст", lines=20)

        state = gr.State([])

        run_btn = gr.Button("🚀 Запустить вопросы из XLSX")

        run_btn.click(
            auto_run_chat_fn,
            inputs=state,
            outputs=[chatbot, context_box],
        )

    demo.launch()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rag_config",
        type=Path,
        default="./configuration.json",
    )

    parser.add_argument(
        "--xlsx",
        type=Path,
        help="Path to questions xlsx. If given -> auto QA mode."
    )

    args = parser.parse_args()

    model, tokenizer, retriever = initialize_rag(args.rag_config)

    if args.xlsx:
        run_auto()
    else:
        run_manual()
