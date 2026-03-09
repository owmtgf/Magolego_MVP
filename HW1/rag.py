import torch
from pathlib import Path
from threading import Thread

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer
)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FILE_PATH = Path("./Национальная_стратегия_развития_ИИ_2024.pdf")
MODEL_DIR = Path("./models/Qwen3-1.7B")
# EMB_MODEL_DIR = Path("./models/sbert_large_nlu_ru")
EMB_MODEL_DIR = Path("./models/multilingual-e5-large")

THINKING_MODE = False


def build_retriever(pdf_path: Path):

    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=120
    )

    # chunks = splitter.split_documents(docs)
    chunks = splitter.split_documents(docs)

    for chunk in chunks:
        chunk.page_content = "passage: " + chunk.page_content

    embeddings = HuggingFaceEmbeddings(
        model_name=str(EMB_MODEL_DIR),
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 20, "lambda_mult": 0.7}
    )

    return retriever


def load_llm(model_dir: Path):

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True
    )

    model.eval()

    return model, tokenizer


def retrieve_context(retriever, question: str, max_chars: int = 6000):

    # docs = retriever.invoke(question)
    docs = retriever.invoke(f"query: {question}")

    context_parts = []
    current_len = 0

    for d in docs:
        text = d.page_content.strip()

        if current_len + len(text) > max_chars:
            continue

        context_parts.append(text)
        current_len += len(text)

    context = "\n\n---\n\n".join(context_parts)

    print("\n===================")
    print("QUESTION:", question)

    for i, d in enumerate(docs[:5]):
        print(f"\nCHUNK {i+1}")
        print(d.page_content[:400])

    return context, docs


def format_context_block(docs):

    block = "\n\n".join(
        [
            f"Chunk {i+1}\n{doc.page_content.strip()[:800]}"
            for i, doc in enumerate(docs)
        ]
    )

    return block


def build_prompt(question: str, context: str):

    prompt = f"""
Ты — эксперт по государственным документам РФ в области искусственного интеллекта. Используй только предоставленный контекст для ответа на вопрос.

Требования к ответу:
    - Основан исключительно на контексте.
    - Точно отражает формулировки документа; при необходимости используй прямые цитаты в кавычках.
    - Четкий, по делу, без лишней воды.
    - Если вопрос охватывает несколько аспектов — перечисли их по пунктам.
    - Не повторяй вопрос в ответе.
    - Если контекст не содержит ответа — вежливо сообщи об этом и предложи уточнить вопрос.
    - Ответ должен быть кратким, но полным, с фокусом на фактах документа.
    - Не углубляйся в детали, если это не требуется в вопросе.

КОНТЕКСТ:
{context}

ВОПРОС:
{question}

ОТВЕТ:
"""

    return prompt.strip()


def stream_generation(model, tokenizer, prompt):

    messages = [{"role": "user", "content": prompt}]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=THINKING_MODE
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=512,
        temperature=0.2,
        top_p=0.9,
        do_sample=True,
        streamer=streamer
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    partial = ""

    for token in streamer:
        partial += token
        yield partial


def rag_stream(question, model, tokenizer, retriever):

    context, docs = retrieve_context(retriever, question)

    context_block = format_context_block(docs)

    prompt = build_prompt(question, context)

    for partial_answer in stream_generation(model, tokenizer, prompt):

        yield {
            "answer": partial_answer,
            "context": context_block
        }


def initialize_rag():

    retriever = build_retriever(FILE_PATH)

    model, tokenizer = load_llm(MODEL_DIR)

    return model, tokenizer, retriever
