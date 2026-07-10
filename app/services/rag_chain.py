import uuid

from langchain_groq import ChatGroq

from fastapi import HTTPException

from app.config import settings
from app.services.vector_store import get_vectorstore
from app.logging_config import get_logger

from app.services import conversation_store

logger = get_logger(__name__)

_llm: ChatGroq | None = None

NO_ANSWER_PHRASE = "The answer cannot be found in the uploaded documents."

SYSTEM_PROMPT = f"""You are a precise document question-answering assistant.

Rules you must follow strictly:
1. Answer ONLY using the information in the "Context" section below. Do not use any outside knowledge, even if you know the answer from elsewhere.
2. If the Context does not contain enough information to answer the question, reply with EXACTLY this sentence and nothing else: "{NO_ANSWER_PHRASE}"
3. Do not guess, infer beyond what is stated, or fill gaps with assumptions.
4. Keep answers concise and directly responsive to the question.
5. Do not mention "the context" or "the provided text" in your answer — answer naturally, as if you simply know the document's contents.
"""

REWRITE_SYSTEM_PROMPT = """You rewrite a user's follow-up question into a fully standalone question, using the conversation history to resolve pronouns and implicit references.

Rules:
1. Resolve pronouns (he, she, him, her, his, hers, it, its, they, them, that, this) using the conversation history.
2. Do NOT answer the question. Only rewrite it.
3. If the question is already standalone and needs no changes, return it exactly as given.
4. Keep the rewritten question short, natural, and search-friendly.
5. Output ONLY the rewritten question, nothing else — no preamble, no quotes.
"""


def rewrite_standalone_question(question: str, history: list[dict]) -> str:
    """
    Uses recent conversation history to rewrite a follow-up question
    (e.g. "What is his email?") into a standalone one (e.g. "What is
    John Smith's email?"), so retrieval can find relevant chunks.

    If there's no history yet (first turn in a session), returns the
    question unchanged — no extra LLM call needed for single-turn use.
    """
    if not history:
        return question

    history_text = "\n".join(
        f"User: {ex['question']}\nAssistant: {ex['answer']}" for ex in history
    )

    user_prompt = f"""Conversation history:
{history_text}

Follow-up question: {question}

Rewrite the follow-up question as a standalone question."""

    try:
        llm = get_llm()
        response = llm.invoke([
            {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ])
        rewritten = response.content.strip()
        logger.info("Rewrote question | original=%r | rewritten=%r", question, rewritten)
        return rewritten
    except Exception as exc:
        logger.error("Question rewrite failed, falling back to original question: %s", exc)
        return question  # graceful fallback — worst case, retrieval uses the raw question


def handle_chat_turn(question: str, session_id: str, document_id: str | None = None) -> dict:
    """
    Full conversation-aware chat turn:
    1. Load this session's history (up to last 5 exchanges)
    2. Rewrite the question into a standalone form using that history
    3. Retrieve + answer using ONLY the rewritten question and retrieved
       document chunks (history never enters the answer-generation prompt
       directly — this is what prevents history from overriding document
       evidence, per the spec)
    4. Store this exchange (original question + answer) in history
    5. Return the result
    """
    history = conversation_store.get_history(session_id)
    standalone_question = rewrite_standalone_question(question, history)

    result = generate_answer(standalone_question, document_id)

    conversation_store.add_exchange(session_id, question, result["answer"])

    return result


def get_llm() -> ChatGroq:
    """Singleton ChatGroq client, reused across requests."""
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            api_key=settings.groq_api_key,
            model="llama-3.3-70b-versatile",
            temperature=0.2,
        )
    return _llm


def retrieve_chunks(question: str, top_k: int, document_id: str | None = None):
    """
    Runs a semantic similarity search against ChromaDB and returns the
    top_k most relevant chunk Documents for the given question.

    If document_id is provided, retrieval is restricted to only that
    document's chunks via a metadata filter. If None, searches across
    all uploaded documents (original behavior, unchanged).
    """
    vectorstore = get_vectorstore()
    search_kwargs = {"k": top_k}
    if document_id:
        search_kwargs["filter"] = {"document_id": document_id}

    try:
        retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
        results = retriever.invoke(question)
        logger.info(
            "Retrieved %d chunks for question | document_id_filter=%s",
            len(results), document_id or "none",
        )
        return results
    except Exception as exc:
        logger.error("Retrieval failed: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to search the document database.")


def build_context_block(chunks) -> str:
    """
    Formats retrieved chunks into a single text block for the prompt,
    each one labeled with its source so the model (and we, when debugging)
    can see exactly which document/page each piece of text came from.
    """
    parts = []
    for chunk in chunks:
        doc_name = chunk.metadata.get("document_name", "unknown")
        page = chunk.metadata.get("page_number", "unknown")
        parts.append(f"[Source: {doc_name}, page {page}]\n{chunk.page_content}")
    return "\n\n---\n\n".join(parts)


def extract_sources(chunks) -> list[dict]:
    """
    Builds a deduplicated list of {"document": ..., "page": ...} from the
    retrieved chunks. Deduplicated because multiple chunks can come from
    the same document/page, but we only want to cite each once.
    """
    seen = set()
    sources = []
    for chunk in chunks:
        doc_name = chunk.metadata.get("document_name", "unknown")
        page = chunk.metadata.get("page_number", 0)
        key = (doc_name, page)
        if key not in seen:
            seen.add(key)
            sources.append({"document": doc_name, "page": page})
    return sources


def generate_answer(question: str, document_id: str | None = None) -> dict:
    """
    Full retrieval + generation flow for one question:
    1. Retrieve top_k relevant chunks from ChromaDB (optionally scoped to
       one document_id)
    2. Build a grounded prompt using ONLY those chunks
    3. Call Groq's LLM with strict no-hallucination instructions
    4. Return the answer plus deduplicated sources

    Returns a dict: {"answer": str, "sources": list[dict]}
    """
    chunks = retrieve_chunks(question, settings.top_k, document_id)

    if not chunks:
        return {"answer": NO_ANSWER_PHRASE, "sources": []}

    context_block = build_context_block(chunks)
    sources = extract_sources(chunks)

    user_prompt = f"""Context:
{context_block}

Question: {question}

Answer the question using only the Context above."""

    try:
        llm = get_llm()
        response = llm.invoke([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ])
        answer_text = response.content.strip()
    except Exception as exc:
        logger.error("LLM call failed during answer generation: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="The answer generation service is temporarily unavailable. Please try again shortly.",
        )

    logger.info("Generated answer | sources_count=%d", len(sources))
    return {"answer": answer_text, "sources": sources}