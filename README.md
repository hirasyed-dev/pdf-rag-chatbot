# AI PDF Chatbot

A web app that lets you upload PDFs (or index a folder of them), ask questions in plain language, and get short answers with **page-level citations**. Click a page link and the app opens that page with the matching sentence highlighted. If the documents do not contain the answer, it says "Not found in document." instead of guessing.

## Features

- Upload PDFs (up to 20 MB / 200 pages) or index an existing folder.
- Ask questions and get answers with clickable page links such as `p. 2`.
- Page viewer with the supporting sentence highlighted.
- Search tab that shows the closest passages without using an AI model.
- "Not found in document." when the question is unrelated to the PDFs.
- Answers by Gemini, with an automatic backup model if the first one is busy.
- Works without an API key too: it then shows the closest passages (passage mode).
- Duplicate uploads are detected, and scanned (image-only) PDFs are rejected with a clear message.

## How it works

1. **Extract**: PyMuPDF reads the text page by page.
2. **Chunk**: text is split into chunks of about 450 tokens that never cross a page boundary, so every citation points to one exact page.
3. **Embed**: a local model (`BAAI/bge-small-en-v1.5`, sentence-transformers) turns chunks into vectors.
4. **Store**: ChromaDB holds the vectors, SQLite tracks the documents.
5. **Retrieve**: the best passages for a question are found with semantic search. Passages below a relevance score (`MIN_SCORE`) are dropped.
6. **Answer**: the passages go to the language model, which must cite them as `[1]`, `[2]`. The app turns these into page links.

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/>. API docs are at <http://127.0.0.1:8000/docs>.

On macOS or Linux, use `source venv/bin/activate` and `cp .env.example .env`.

## Configuration (`.env`)

Never commit your `.env` file. It is listed in `.gitignore`.

| Variable | Meaning |
| --- | --- |
| `GEMINI_API_KEY` | Your Google AI Studio key (free to create). |
| `GEMINI_MODEL` | Main Gemini model, for example `gemini-flash-lite-latest`. |
| `GEMINI_BACKUP_MODEL` | Optional. Tried if the main model is busy. Default: `gemini-flash-latest`. |
| `MIN_SCORE` | Optional. Relevance cut-off from 0 to 1. Default: `0.38`. |
| `LIBRARY_DIR` | Folder used by "Index library folder". |
| `EMBEDDING_MODEL` | Local embedding model name. |
| `OPENAI_*`, `OLLAMA_*` | Optional settings for OpenAI-compatible or local Ollama models. |

With no key set, the app runs in passage mode.

## API

| Method | Endpoint | What it does |
| --- | --- | --- |
| GET | `/` | Web interface |
| GET | `/status` | Document count and active answer backend |
| POST | `/documents` | Upload a PDF (validate, extract, chunk, embed, store) |
| GET | `/documents` | List indexed documents |
| GET | `/documents/{doc_id}/file` | Stream the original PDF |
| GET | `/documents/{doc_id}/pages/{page_number}` | Text of one page, for highlighting |
| DELETE | `/documents/{doc_id}` | Delete a document and its vectors |
| POST | `/index-folder` | Index all PDFs in `LIBRARY_DIR` |
| GET | `/search?q=...&top_k=5&doc_id=...&page=...` | Semantic search with page citations (no LLM) |
| POST | `/chat` | Question answering with inline page citations |

## Tests and benchmark

```
pytest
```

The `benchmark/` folder holds the test questions and the recorded results.

## Design decisions

- Chunks never cross page boundaries, so every citation points to the exact page.
- Chunk size is about 450 tokens with a 50 token overlap.
- Embeddings run locally, so documents are not sent anywhere for indexing.
- A document id is the hash of the file content, so uploading the same PDF twice never creates duplicates.
- The API key is sent in a request header, never in the URL, so it cannot leak into logs or error messages.
- If the AI service is unavailable, the app falls back to showing the closest passages.