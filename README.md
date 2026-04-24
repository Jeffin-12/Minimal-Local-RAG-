# Local RAG Document Question Answering System

A minimal Retrieval-Augmented Generation (RAG) pipeline built using a fully local stack:

* **LLM**: Ollama (LLaMA 3 or any local model)
* **Vector Search**: FAISS
* **Embeddings**: SentenceTransformers

This project demonstrates how to construct a document QA system without relying on external APIs.

---

## Overview

This system answers user queries by:

1. Loading local documents
2. Splitting them into chunks
3. Converting chunks into vector embeddings
4. Retrieving the most relevant chunks using FAISS
5. Passing retrieved context to a local LLM for answer generation

---

## Architecture

```
Documents → Chunking → Embeddings → FAISS Index
                               ↓
Query → Embedding → Similarity Search → Top-K Chunks
                               ↓
                    Prompt Construction → LLM (Ollama) → Answer
```

---

## Features

* Fully local (no external API calls)
* End-to-end RAG pipeline
* FAISS-based similarity search
* Prompt-constrained answer generation
* Simple CLI interface

---

## Tech Stack

| Component       | Tool                           |
| --------------- | ------------------------------ |
| Embeddings      | SentenceTransformers           |
| Vector Database | FAISS                          |
| Language Model  | Ollama (LLaMA 3, Mistral etc.) |
| Language        | Python                         |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/local-rag-qa.git
cd local-rag-qa
```

### 2. Install dependencies

```bash
pip install faiss-cpu sentence-transformers ollama numpy
```

### 3. Start Ollama model

```bash
ollama run llama3
```

---

## Usage

### 1. Add documents

Place `.txt` files inside a `data/` folder.

### 2. Run the system

```bash
python main.py
```

### 3. Ask a question

```
Enter your question: What is TCP congestion control?
```

---

## Example Output

```
--- Retrieved Context ---
Chunk 1:
TCP uses congestion control algorithms such as slow start...

Chunk 2:
The congestion window increases exponentially...

--- Answer ---
TCP congestion control is a mechanism...
```

---

## Project Structure

```
.
├── main.py
├── data/
│   ├── doc1.txt
│   ├── doc2.txt
├── README.md
```

---

## Limitations

This is a baseline implementation. Known issues:

* FAISS index is rebuilt on every run
* No document metadata tracking
* Chunking is character-based (not token-aware)
* No hybrid retrieval (BM25 + dense)
* No reranking stage
* No evaluation metrics (precision@k, recall@k)
* No persistence layer

---

## Possible Improvements

* Persist FAISS index (`faiss.write_index`)
* Add metadata mapping (chunk → source file)
* Token-aware chunking (tiktoken or similar)
* Hybrid retrieval (BM25 + embeddings)
* Cross-encoder reranking
* REST API (FastAPI)
* UI (Streamlit)
* Benchmarking (latency + retrieval quality)

---

## Learning Outcomes

* Understand internal mechanics of RAG systems
* Implement vector search from scratch
* Control LLM outputs using constrained prompting
* Analyze retrieval quality and system limitations

---

## License

MIT License
