# LangChain — GenAI Learning & Reference Projects

A structured collection of hands-on LangChain implementations covering the core building blocks of LLM application development: prompt engineering, chat models, chatbots with memory, retrieval-augmented generation (RAG), document ingestion, text splitting, embeddings, and vector stores.

This repository is organized as a progressive curriculum — each numbered module builds on concepts from the previous one, moving from simple LLM calls to full conversational RAG pipelines.

## Tech Stack

- **Framework:** [LangChain](https://www.langchain.com/) (Expression Language / LCEL, Chains, Runnables)
- **LLM Providers:** OpenAI (GPT-4o), Groq (Llama 3.3), Ollama (local models — Gemma, Llama2)
- **Embeddings:** OpenAI Embeddings, Ollama Embeddings, HuggingFace Sentence Transformers
- **Vector Stores:** FAISS, Chroma
- **Serving/UI:** FastAPI + LangServe, Streamlit
- **Observability:** LangSmith (tracing)
- **Other:** BeautifulSoup4, PyPDF/PyMuPDF, Wikipedia & Arxiv loaders, python-dotenv

## Repository Structure

```
1-Langchain/
├── 1.1 Basics of Langchain/       LCEL fundamentals + FastAPI/LangServe deployment
├── 1.1-openai/                    Getting started with LangChain + OpenAI, first RAG app
├── 1.2 Building Chatbots with Langchain/   Stateful chatbots with message history
├── 1.2-ollama/                    Local LLM inference via Ollama + Streamlit UI
├── 1.3 Vector stores and Retrievers/       VectorStore & Retriever abstractions
├── 1.4 Conversational Chatbot/    Conversational RAG with chat history awareness
├── 3.2-DataIngestion/             Document loaders (Text, PDF, Web, Wikipedia, Arxiv)
├── 3.3-DataTransformer/           Text splitting strategies (Recursive, Character, HTML, JSON)
├── 4-Embeddings/                  Embedding techniques (OpenAI, Ollama, HuggingFace)
└── 5-VectorStore/                 FAISS and Chroma vector database usage
```

## Module Overview

### 1.1 Basics of LangChain
Introduces LangChain Expression Language (LCEL) for chaining prompts, models, and output parsers. Demonstrates calling both open-source models (via Groq — Llama 3) and OpenAI models, and deploys a translation chain as a production-style REST API using **FastAPI** and **LangServe** (`serve.py` / `client.py`).

### 1.1-openai
A quickstart on wiring LangChain with OpenAI: prompt templates, chat models, and output parsers. Also includes a first end-to-end **RAG pipeline** — scraping a web page, splitting it into chunks, embedding with `OpenAIEmbeddings`, storing in FAISS, and answering questions using a retrieval chain.

### 1.2 Building Chatbots with LangChain
Covers building a stateful, conversational chatbot using `RunnableWithMessageHistory` and `ChatMessageHistory`. Includes session-based memory, prompt templates with `MessagesPlaceholder`, multi-language responses, and trimming conversation history to stay within context limits.

### 1.2-ollama
Runs the same GenAI patterns entirely on **local, open-source models via Ollama** (no external API dependency). Includes a Streamlit-based Q&A demo app (see the dedicated [README](1-Langchain/1.2-ollama/README.md) for details).

### 1.3 Vector Stores and Retrievers
Explains LangChain's `Document`, `VectorStore`, and `Retriever` abstractions, using HuggingFace embeddings and demonstrating similarity search (with and without scores) and retriever-based chain integration.

### 1.4 Conversational Chatbot
A complete **conversational RAG system**: ingests and chunks blog content, builds a Chroma-backed retriever, and adds a history-aware retriever so follow-up questions are contextualized using prior conversation turns — producing a chatbot that can reason over both documents and dialogue history.

### 3.2 Data Ingestion
Demonstrates LangChain's document loader ecosystem: plain text, PDF (PyMuPDF), web pages, Wikipedia, and Arxiv — the entry point for bringing external data into any RAG pipeline.

### 3.3 Data Transformers (Text Splitting)
Compares text-splitting strategies used before embedding: `RecursiveCharacterTextSplitter`, `CharacterTextSplitter`, `HTMLHeaderTextSplitter`, and `RecursiveJsonSplitter` — each suited to different document structures.

### 4. Embeddings
Benchmarks embedding generation across providers: OpenAI (`text-embedding-3-large` with configurable dimensions), Ollama (local embeddings), and HuggingFace Sentence Transformers.

### 5. Vector Stores
Hands-on usage of **FAISS** and **Chroma** — building an index, similarity search, similarity search with relevance scores, converting a store into a retriever, and persisting/reloading an index from disk.

## Getting Started

1. Clone the repository and create a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the project root with the required API keys:
   ```
   OPENAI_API_KEY=...
   GROQ_API_KEY=...
   HF_TOKEN=...
   LANGCHAIN_API_KEY=...
   LANGCHAIN_PROJECT=...
   ```
4. Open the notebooks in Jupyter/VS Code, or run a standalone app, e.g.:
   ```bash
   streamlit run "1-Langchain/1.2-ollama/app.py"
   ```

## Notes

- Some modules (e.g., `1.2-ollama`) require [Ollama](https://ollama.com/) installed locally with the relevant model pulled (e.g., `ollama pull gemma:2b`).
- Vector store artifacts (`faiss_index/`, `chroma_db/`) are git-ignored since they are generated locally.
