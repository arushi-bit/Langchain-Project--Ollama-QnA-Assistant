# 1.2 — LangChain with Ollama (Local LLMs)

This module demonstrates running LangChain applications entirely against **local, open-source models** served by [Ollama](https://ollama.com/), removing the dependency on paid third-party LLM APIs for experimentation.

## Contents

| File | Description |
|---|---|
| `app.py` | A Streamlit web app that answers free-form user questions using a locally running Gemma model. |
| `Simpleapp.ipynb` | A notebook walking through a retrieval-augmented generation (RAG) pipeline — web scraping, chunking, embedding, vector storage, and retrieval-based question answering. |

## `app.py` — Streamlit Q&A App

A minimal but complete example of an LLM-powered web app:

- Loads environment variables via `python-dotenv` and enables **LangSmith tracing** for observability.
- Defines a `ChatPromptTemplate` with a system instruction and a user question slot.
- Uses `langchain_community.llms.Ollama` to run inference locally against the **`gemma:2b`** model — no API key or internet connection required for the LLM call itself.
- Composes the prompt, model, and a `StrOutputParser` into a single LCEL chain: `prompt | llm | output_parser`.
- Wraps the chain in a **Streamlit** UI (`st.title`, `st.text_input`, `st.write`) so a user can type a question and see the model's response rendered in the browser.

**Run it:**
```bash
ollama pull gemma:2b
streamlit run app.py
```

## `Simpleapp.ipynb` — RAG Pipeline

Walks through the standard LangChain RAG workflow end to end:

1. **Ingestion** — scrapes a documentation page using `WebBaseLoader`.
2. **Splitting** — chunks the scraped content with `RecursiveCharacterTextSplitter` (1000-character chunks, 200-character overlap).
3. **Embedding & Storage** — embeds chunks with `OpenAIEmbeddings` and indexes them in a `FAISS` vector store.
4. **Retrieval** — runs similarity search to fetch the most relevant chunks for a query.
5. **Generation** — builds a `create_stuff_documents_chain` with `ChatOpenAI` (`gpt-4o`) to answer questions grounded strictly in the retrieved context.
6. **Retrieval Chain** — combines the retriever and document chain via `create_retrieval_chain` so the entire pipeline runs from a single `invoke({"input": ...})` call.

## Requirements

- [Ollama](https://ollama.com/) installed and running locally, with the target model pulled (`ollama pull gemma:2b`).
- A `.env` file at the project root containing `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`, and (for the notebook) `OPENAI_API_KEY`.
- Python dependencies from the root [`requirements.txt`](../../requirements.txt), plus `streamlit`.
