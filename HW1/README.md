# 🤖 RAG Assistant for the Russian National AI Strategy

This project implements a **Retrieval-Augmented Generation (RAG)** system for answering questions about the document:

**"Национальная стратегия развития искусственного интеллекта в Российской Федерации (2024)"**

The system retrieves relevant passages from the document and generates answers using a **local Large Language Model (LLM)**. 

The interface is built with **Gradio** and supports both:

- interactive chat mode
- automatic evaluation mode using an Excel question set

`TextIteratorStreamer` allows the interface to **display answers in real time** as they are generated.

---
## Submission
You can find an answers submission on `./files/test_set_answered.xlsx` or on Google Drive [*.xlsx file](https://docs.google.com/spreadsheets/d/1hpSDVAOuL1CMePv7poxTA3qj4chDcItU/edit?usp=sharing&ouid=111090702240863773358&rtpof=true&sd=true) with a proper submission naming. 

Also a working pipeline [screencast](https://drive.google.com/file/d/10-M_qdt79dsoHZudWy2Z0xzLrwADzMQg/view?usp=sharing) provided. The video was accelerated 16x times, as the inference was carried out on the 10 years-old 4GB Nvidia GPU (1050 TI).

---

# 🏗 System Architecture
`PDF document` -> `Document loader (LangChain)` -> `Text splitting` -> `Embedding model` -> `FAISS vector store` -> `Retriever (MMR search)` -> `Prompt construction` -> `LLM generation (streaming)` -> `Gradio UI`

> The pipeline is implemented in **`rag.py`**


---

# ⚙️ Configuration

All system parameters are stored in:

```
configuration.json
```

Example:

```json
{
  "paths": {
    "pdf_file": "./files/Национальная_стратегия_развития_ИИ_2024.pdf",
    "llm_model_dir": "./models/Qwen3-1.7B",
    "embedding_model_dir": "./models/multilingual-e5-large"
  },

  "system": {
    "thinking_mode": false,
    "device": "auto"
  },

  "retrieval": {
    "chunk_size": 500,
    "chunk_overlap": 120,
    "k": 10,
    "lambda_mult": 0.7
  },

  "generation": {
    "max_new_tokens": 1024,
    "temperature": 0.0,
    "top_p": 0.9,
    "do_sample": false
  }
}
```
> Note that `temperature` and `top_p` parameters are ignored when `do_sample=false`

### Sections

| Section | Description |
|------|------|
| `system` | device and model settings |
| `paths` | locations of models and documents |
| `retrieval` | RAG chunking and retrieval parameters |
| `generation` | LLM generation parameters |

---

# 🧠 Models

The system expects **local models**.

Example structure:

```
models/
├── Qwen3-1.7B
└── multilingual-e5-large
```

Embedding model:
```
multilingual-e5-large
```

LLM:
```
Qwen3-1.7B
```

Paths to models are defined in `configuration.json`.

---

# 💬 Manual Chat Mode

Launch the interactive interface:

```bash
python run_interface.py
```

This opens a **Gradio chat interface** where users can ask questions about the document.

Features:

- streaming responses
- retrieved context display
- document-grounded answers

---

# 🧪 Automatic Evaluation Mode

You can automatically answer a set of questions stored in an Excel file.

Run:

```bash
python run_interface.py --xlsx ./files/test_set.xlsx
```

The system will:

1. Load questions from the file
2. Generate answers using the RAG pipeline
3. Save results into:

```
files/test_set_answered.xlsx
```

---

# 📊 XLSX Format

Input file structure:

| question | answer |
|-|-|
| Какие федеральные законы составляют правовую основу стратегии? | |
| Что понимается под искусственным интеллектом? | |

After running the system:

| question | answer |
|--------|--------|
| ... | generated answer |

---

# 🧩 Prompt Template

The base prompt is defined in:

```
prompts.py
```

The LLM is instructed to:

- answer strictly based on retrieved context
- quote document fragments if necessary
- respond concisely and formally in Russian
