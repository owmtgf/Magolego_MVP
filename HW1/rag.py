import json
from pathlib import Path
from threading import Thread
from pprint import pprint

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer
)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from prompts import BASE_PROMPT


CONFIG = None


def build_prompt(question: str, context: str):
    return BASE_PROMPT.format(
        context=context,
        question=question
    ).strip()


def build_retriever(model_dir: Path, pdf_path: Path):
    def _resolve_device(device_config: str):
        if device_config == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device_config
    
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CONFIG["retrieval"]["chunk_size"],
        chunk_overlap=CONFIG["retrieval"]["chunk_overlap"],
    )

    chunks = splitter.split_documents(docs)

    for chunk in chunks:
        chunk.page_content = "passage: " + chunk.page_content

    embeddings = HuggingFaceEmbeddings(
        model_name=str(model_dir),
        model_kwargs={"device": _resolve_device(CONFIG["system"]["device"])},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": CONFIG["retrieval"]["k"], 
            "lambda_mult": CONFIG["retrieval"]["lambda_mult"],
        }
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
        device_map=CONFIG["system"]["device"],
        trust_remote_code=True
    )
    model.eval()

    return model, tokenizer


def stream_generation(model, tokenizer, prompt):

    messages = [{"role": "user", "content": prompt}]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=CONFIG["system"]["thinking_mode"]
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=CONFIG["generation"]["max_new_tokens"],
        temperature=CONFIG["generation"]["temperature"],
        top_p=CONFIG["generation"]["top_p"],
        do_sample=CONFIG["generation"]["do_sample"],
        streamer=streamer
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    partial = ""
    for token in streamer:
        partial += token
        yield partial


def rag_stream(question, model, tokenizer, retriever):
    def _format_context_block(docs):
        block = "\n\n".join(
            [
                f"Chunk {i+1}\n{doc.page_content.strip()}"
                for i, doc in enumerate(docs)
            ]
        )
        return block
        
    def _retrieve_context(retriever, question: str):

        docs = retriever.invoke(f"query: {question}")
        context_parts = []

        for d in docs:
            text = d.page_content.strip()
            context_parts.append(text)

        context = "\n\n---\n\n".join(context_parts)
        return context, docs

    context, docs = _retrieve_context(retriever, question)
    context_block = _format_context_block(docs)
    prompt = build_prompt(question, context)

    for partial_answer in stream_generation(model, tokenizer, prompt):
        yield {
            "answer": partial_answer,
            "context": context_block
        }


def initialize_rag(config_path: Path):
    global CONFIG
    
    with open(config_path, "r", encoding="utf-8") as f:
        CONFIG = json.load(f)
    print("Using configuration:")
    pprint(CONFIG)


    retriever = build_retriever(
        model_dir=CONFIG["paths"]["embedding_model_dir"],
        pdf_path=CONFIG["paths"]["pdf_file"],
    )

    model, tokenizer = load_llm(
        model_dir=CONFIG["paths"]["llm_model_dir"]
    )

    return model, tokenizer, retriever
