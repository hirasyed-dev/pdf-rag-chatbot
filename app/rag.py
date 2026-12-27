"""RAG answer generation with page-level citations.

Supports OpenAI-compatible APIs, Google Gemini, local Ollama, and a zero-config
extractive fallback so the chatbot always works out of the box.
"""
import logging
import os
import re
import time

import httpx

from app import config, vector_store

log = logging.getLogger("rag")

# Passages scoring below this are treated as "not in the document".
# Raise it to be stricter, lower it if real questions get "Not found".
# Override in .env with MIN_SCORE=0.40
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.38"))

NOT_FOUND = "Not found in document."

FRIENDLY_NOTE = "The AI service did not respond, so these are the closest passages instead."

SYSTEM_PROMPT = (
    "You answer questions strictly from the numbered PDF excerpts provided. "
    "Reply in one to three clear sentences of plain language. "
    "End every sentence with the bracketed number of the excerpt it came from, like [1] or [2]. "
    "Never add information that is not in the excerpts. "
    f"If the excerpts do not contain the answer, reply with exactly: {NOT_FOUND}"
)

RETRY_STATUS = {429, 500, 502, 503, 504}


def active_backend() -> dict:
    """Return the currently configured LLM backend (or extractive fallback)."""
    if config.OPENAI_API_KEY:
        return {"mode": "openai", "model": config.OPENAI_MODEL}
    if config.GEMINI_API_KEY:
        return {"mode": "gemini", "model": config.GEMINI_MODEL}
    if config.OLLAMA_MODEL:
        return {"mode": "ollama", "model": config.OLLAMA_MODEL}
    return {"mode": "extractive", "model": "local-extractive-rag"}


def _build_context(hits: list[dict]) -> str:
    blocks = []
    for idx, hit in enumerate(hits, start=1):
        blocks.append(
            f"[{idx}] File: {hit['filename']} | Page {hit['page_number']}\n{hit['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def _call_openai(question: str, context: str, history: list[dict]) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-6:]:
        role = turn.get("role")
        content = turn.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append(
        {
            "role": "user",
            "content": f"Context excerpts:\n\n{context}\n\nQuestion: {question}",
        }
    )

    url = f"{config.OPENAI_BASE_URL.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {config.OPENAI_API_KEY}"}
    payload = {
        "model": config.OPENAI_MODEL,
        "messages": messages,
        "temperature": 0.2,
    }
    resp = httpx.post(url, headers=headers, json=payload, timeout=45.0)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _call_gemini(question: str, context: str, history: list[dict]) -> str:
    # The key goes in a header, never in the URL, so it can't leak into error messages or logs.
    headers = {"x-goog-api-key": config.GEMINI_API_KEY}

    history_text = ""
    if history:
        recent = [
            f"{t.get('role', 'user').title()}: {t.get('content', '')}"
            for t in history[-4:]
            if t.get("content")
        ]
        if recent:
            history_text = "Recent conversation:\n" + "\n".join(recent) + "\n\n"

    prompt = (
        f"{SYSTEM_PROMPT}\n\n{history_text}"
        f"Context excerpts:\n\n{context}\n\nQuestion: {question}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }

    # Main model first, then a backup model if the main one is busy or fails.
    models = [config.GEMINI_MODEL]
    backup = os.getenv("GEMINI_BACKUP_MODEL", "gemini-flash-latest").strip()
    if backup and backup not in models:
        models.append(backup)

    last = None
    for model in models:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        for attempt in range(2):
            try:
                resp = httpx.post(url, headers=headers, json=payload, timeout=20.0)
            except httpx.TimeoutException:
                last = f"{model}: timeout"
            else:
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    except (KeyError, IndexError, ValueError):
                        last = f"{model}: empty reply"
                        break
                last = f"{model}: {resp.status_code}"
                if resp.status_code not in RETRY_STATUS:
                    break  # e.g. 404 or 400: retrying won't help, go to the backup model
            if attempt < 1:
                time.sleep(1.5)
        print(f"Gemini model failed ({last}); trying next model" if model != models[-1] else f"Gemini model failed ({last})")
    raise RuntimeError(f"Gemini busy or unreachable (last: {last})")


def _call_ollama(question: str, context: str, history: list[dict]) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-6:]:
        role = turn.get("role")
        content = turn.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append(
        {
            "role": "user",
            "content": f"Context excerpts:\n\n{context}\n\nQuestion: {question}",
        }
    )
    url = f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
    payload = {"model": config.OLLAMA_MODEL, "messages": messages, "stream": False}
    resp = httpx.post(url, json=payload, timeout=60.0)
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def _extractive_answer(question: str, hits: list[dict]) -> str:
    """Closest passages, used when no LLM is configured or the LLM call fails."""
    keywords = {
        w.lower()
        for w in re.findall(r"[a-zA-Z0-9]{3,}", question)
        if w.lower() not in {"what", "when", "where", "which", "that", "this", "with", "from", "about", "does", "have", "they", "their"}
    }

    lines = ["Closest passages from your documents:\n"]
    for idx, hit in enumerate(hits[:3], start=1):
        text = hit["text"].replace("\n", " ").replace("●", " ")
        text = re.sub(r"\s+", " ", text).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 15]
        if sentences and keywords:
            ranked = sorted(
                sentences,
                key=lambda s: sum(1 for k in keywords if k in s.lower()),
                reverse=True,
            )
            excerpt = " ".join(ranked[:2])
        else:
            excerpt = text

        if len(excerpt) > 320:
            excerpt = excerpt[:317].rstrip() + "..."

        lines.append(f"- {excerpt} [{idx}]")

    return "\n".join(lines)


def _normalize_citations(text: str) -> str:
    """Turn '[1, 2]' into '[1] [2]' so every citation becomes a clickable link."""

    def repl(match: re.Match) -> str:
        return " ".join(f"[{n}]" for n in re.findall(r"\d+", match.group(0)))

    return re.sub(r"\[\d+(?:\s*,\s*\d+)+\]", repl, text)


def _is_not_found(answer: str) -> bool:
    return answer.strip().lower().startswith("not found in document")


def _generate(mode: str, question: str, context: str, history: list[dict]) -> str:
    if mode == "openai":
        return _call_openai(question, context, history)
    if mode == "gemini":
        return _call_gemini(question, context, history)
    return _call_ollama(question, context, history)


def _has_valid_citation(answer: str, hit_count: int) -> bool:
    return any(1 <= int(n) <= hit_count for n in re.findall(r"\[(\d+)\]", answer))


def _result(question, answer, mode, model, citations, started, note=None) -> dict:
    result = {
        "question": question,
        "answer": answer,
        "mode": mode,
        "model": model,
        "citations": citations,
        "took_ms": round((time.perf_counter() - started) * 1000),
    }
    if note:
        result["note"] = note
    return result


def answer_question(
    question: str,
    top_k: int = 5,
    doc_ids: list[str] | None = None,
    page: int | None = None,
    history: list[dict] | None = None,
) -> dict:
    """Retrieve relevant chunks and generate a cited answer."""
    started = time.perf_counter()
    backend = active_backend()
    mode, model = backend["mode"], backend["model"]

    found = vector_store.search(question, top_k=top_k, doc_ids=doc_ids, page_number=page)

    if not found:
        return _result(
            question,
            "No documents are indexed yet. Add a PDF, then ask your question.",
            mode, model, [], started,
        )

    # Keep only passages that are relevant enough.
    hits = [h for h in found if h["score"] >= MIN_SCORE]
    if not hits:
        return _result(question, NOT_FOUND, mode, model, [], started)

    context = _build_context(hits)
    history = history or []
    fallback_note = None

    try:
        if mode == "extractive":
            answer = _extractive_answer(question, hits)
        else:
            answer = _normalize_citations(_generate(mode, question, context, history))
            if not _is_not_found(answer) and not _has_valid_citation(answer, len(hits)):
                # The model forgot to cite. Ask once more before giving up.
                log.warning("Answer had no citation, retrying once: %s", answer[:200])
                retry_question = (
                    f"{question}\n\nAnswer using only the excerpts, and end each sentence "
                    "with the excerpt number in brackets, like [1]."
                )
                answer = _normalize_citations(_generate(mode, retry_question, context, history))
    except Exception as exc:
        # Log the reason in the terminal, but show only a friendly note on screen.
        log.warning("LLM call failed: %s", exc)
        mode = "extractive"
        model = "local-extractive-rag"
        fallback_note = FRIENDLY_NOTE
        answer = _extractive_answer(question, hits)

    # The model said it could not answer, or it still answered without citing a source.
    if mode != "extractive":
        if _is_not_found(answer) or not _has_valid_citation(answer, len(hits)):
            log.warning("Returning 'Not found'. Model replied: %s", answer[:300])
            return _result(question, NOT_FOUND, mode, model, [], started, fallback_note)

    citations = [
        {
            "index": idx,
            "doc_id": h["doc_id"],
            "filename": h["filename"],
            "page_number": h["page_number"],
            "score": h["score"],
            "snippet": h["snippet"],
            "text": h["text"],
        }
        for idx, h in enumerate(hits, start=1)
    ]
    return _result(question, answer, mode, model, citations, started, fallback_note)
