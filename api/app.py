import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import requests
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

from ingest.build_corpus import build_jsonl_from_txt_folder
from ingest.parse_pdf import parse_folder
from rag.embedder import Embedder
from rag.vector_store import VectorStore


app = FastAPI(title="Legal & Financial RAG System")


# -----------------------------
# Config
# -----------------------------
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "can", "could", "should", "would",
    "this", "that", "these", "those", "it", "its", "their", "them",
    "about", "into", "from", "under", "over", "after", "before", "between",
    "agreement", "document", "clause", "clauses", "section", "sections",
}

MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "2500"))
DEFAULT_TOP_K = int(os.getenv("TOP_K", "10"))
DEFAULT_FINAL_K = int(os.getenv("FINAL_K", "5"))


# -----------------------------
# Helpers
# -----------------------------
def env_bool(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() == "true"


def make_preview(text: str, n: int) -> str:
    if not text:
        return ""
    t = " ".join(text.split())
    return t[:n] + ("…" if len(t) > n else "")


def clamp_int(value: Optional[int], default: int, min_v: int, max_v: int) -> int:
    if value is None:
        value = default
    return max(min_v, min(max_v, int(value)))


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:[-_/][a-z0-9]+)?", text.lower())


def query_hint_terms(question: str) -> List[str]:
    toks = tokenize(question)
    hints = []
    for t in toks:
        if len(t) >= 4 and t not in STOPWORDS:
            hints.append(t)
    # 去重但保序
    seen = set()
    out = []
    for t in hints:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:8]


def hit_payload(hit: Any) -> Dict[str, Any]:
    if isinstance(hit, dict):
        return hit.get("payload", {}) or {}
    return getattr(hit, "payload", {}) or {}


def hit_score(hit: Any) -> float:
    if isinstance(hit, dict):
        return float(hit.get("score", 0.0))
    return float(getattr(hit, "score", 0.0))


def hit_unique_key(hit: Any) -> Tuple[str, str]:
    payload = hit_payload(hit)
    return (
        str(payload.get("source_id", "unknown")),
        str(payload.get("chunk_id", "unknown")),
    )


def normalize_hit(
    hit: Any,
    preview_chars: int = 300,
    include_full_text: bool = False,
) -> Dict[str, Any]:
    payload = hit_payload(hit)
    text = payload.get("text", "") or ""

    item = {
        "source_id": payload.get("source_id", "unknown"),
        "title": payload.get("title", payload.get("source_id", "unknown")),
        "section_title": payload.get("section_title", "General"),
        "chunk_id": payload.get("chunk_id", "unknown"),
        "char_start": payload.get("char_start"),
        "char_end": payload.get("char_end"),
        "score": round(hit_score(hit), 6),
        "preview": make_preview(text, preview_chars),
    }

    if include_full_text:
        item["text"] = text

    return item


def build_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
    joined = []

    for i, c in enumerate(contexts, start=1):
        source_id = c.get("source_id", "unknown")
        title = c.get("title", source_id)
        section_title = c.get("section_title", "General")
        chunk_id = c.get("chunk_id", "unknown")
        text = c.get("text", "")

        joined.append(
            f"[{i}] SOURCE: {title} | source_id={source_id} | section={section_title} | chunk={chunk_id}\n"
            f"{text}"
        )

    context_block = "\n\n".join(joined)

    return (
        "You are a legal and financial document QA assistant.\n"
        "Answer the question using ONLY the provided context.\n"
        "Do NOT use outside knowledge.\n"
        "Do NOT invent unsupported facts.\n"
        "If the context is insufficient or the evidence appears inconsistent, reply exactly: I don't know.\n"
        "Give a short direct answer first, then briefly justify it.\n"
        "Always cite the supporting sources using [1], [2], etc.\n\n"
        f"QUESTION:\n{question}\n\n"
        f"CONTEXT:\n{context_block}\n\n"
        "ANSWER:\n"
    )


# -----------------------------
# LLM helpers
# -----------------------------
def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=api_key)


def call_llm_text(system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()

    if provider == "openai":
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

        try:
            client = get_openai_client()
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                timeout=300,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"OpenAI call failed: {type(e).__name__}: {e}",
            )

    elif provider == "ollama":
        url = os.getenv("OLLAMA_URL", "http://localhost:11434").strip()
        model = os.getenv("OLLAMA_MODEL", "phi3:mini").strip()

        try:
            resp = requests.post(
                f"{url}/api/generate",
                json={
                    "model": model,
                    "prompt": user_prompt,
                    "system": system_prompt,
                    "stream": False,
                    "options": {"temperature": temperature},
                },
                timeout=300,
            )
            resp.raise_for_status()
            data = resp.json()
            return (data.get("response") or "").strip()
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Ollama call failed: {type(e).__name__}: {e}",
            )

    raise HTTPException(
        status_code=500,
        detail=f"Unknown LLM_PROVIDER: {provider}",
    )


def generate_answer(prompt: str) -> str:
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            return (
                "OPENAI_API_KEY is not set. Returning retrieved context only.\n\n"



                + prompt.split("CONTEXT:", 1)[-1].strip()[:1200]
            )

    system_prompt = (
        "You are a grounded RAG assistant for legal and financial documents. "
        "Use ONLY the provided context to answer the question. "
        "Do not use outside knowledge. "
        "Do not invent unsupported facts. "
        "If the context is insufficient or the evidence appears inconsistent, reply exactly: I don't know. "
        "Always support answers with citations like [1], [2]."
    )
    return call_llm_text(system_prompt, prompt, temperature=0.0)


# -----------------------------
# Query expansion
# -----------------------------
def parse_query_variants(raw_text: str) -> List[str]:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    cleaned: List[str] = []

    for ln in lines:
        candidate = ln
        if re.match(r"^\d+\.", ln):
            candidate = ln.split(".", 1)[1].strip()
        elif ln.startswith("- "):
            candidate = ln[2:].strip()
        elif ln.startswith("* "):
            candidate = ln[2:].strip()

        if candidate and candidate not in cleaned:
            cleaned.append(candidate)

    return cleaned


def generate_query_variants(question: str) -> List[str]:
    use_expansion = env_bool("QUERY_EXPANSION", "true")
    max_variants = clamp_int(
        int(os.getenv("QUERY_EXPANSION_N", "3")),
        default=3,
        min_v=1,
        max_v=5,
    )

    if not use_expansion:
        return [question]

    system_prompt = (
        "You help improve retrieval for a legal and financial RAG system. "
        "Rewrite a user question into a few short retrieval-oriented search queries. "
        "Preserve meaning. "
        "Prefer wording variants that may appear in contracts, policies, or financial filings. "
        "Return only the rewritten queries, one per line, with no explanation."
    )

    user_prompt = (
        f"Original question:\n{question}\n\n"
        f"Generate {max_variants} alternative retrieval queries.\n"
        "They should be concise, semantically diverse, and useful for dense retrieval."
    )

    try:
        raw = call_llm_text(system_prompt, user_prompt, temperature=0.0)
        variants = parse_query_variants(raw)
    except Exception:
        variants = []

    final_queries = [question]
    for q in variants:
        if q and q not in final_queries:
            final_queries.append(q)

    return final_queries[: max_variants + 1]

def multi_query_search(
    queries: List[str],
    per_query_k: int,
    preview_chars: int,
) -> Tuple[List[Any], Dict[str, List[Dict[str, Any]]]]:
    merged: Dict[Tuple[str, str], Any] = {}
    trace: Dict[str, List[Dict[str, Any]]] = {}

    for q in queries:
        query_vec = embed_query(q)
        hits = vs.search(query_vec, limit=per_query_k)

        trace[q] = [
            normalize_hit(h, preview_chars=preview_chars, include_full_text=False)
            for h in hits
        ]

        for hit in hits:
            key = hit_unique_key(hit)
            if key not in merged or hit_score(hit) > hit_score(merged[key]):
                merged[key] = hit

    merged_hits = list(merged.values())
    merged_hits.sort(key=hit_score, reverse=True)
    return merged_hits, trace


# -----------------------------
# Global init
# -----------------------------
emb = Embedder()
vs = VectorStore(vector_size=emb.dim)

_reranker = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        model_name = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base").strip()
        _reranker = CrossEncoder(model_name)
    return _reranker


def embed_query(text: str) -> List[float]:
    return emb.embed_query(text)


def rerank_hits(question: str, hits: List[Any], final_k: int) -> List[Dict[str, Any]]:
    if not hits:
        return []

    reranker = get_reranker()

    pairs = []
    for h in hits:
        payload = hit_payload(h)
        text = payload.get("text", "") or ""
        pairs.append((question, text))

    scores = reranker.predict(pairs)

    scored_hits = []
    for h, score in zip(hits, scores):
        scored_hits.append(
            {
                "hit": h,
                "rerank_score": float(score),
                "rerank_rank": None,
            }
        )

    scored_hits.sort(key=lambda x: x["rerank_score"], reverse=True)
    scored_hits = scored_hits[:final_k]

    for i, item in enumerate(scored_hits, start=1):
        item["rerank_rank"] = i

    return scored_hits


# -----------------------------
# Schemas
# -----------------------------
class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = None
    preview_chars: int = 300
    include_full_text: bool = False


class AskRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    final_k: Optional[int] = None
    preview_chars: int = 300


class IngestReq(BaseModel):
    pdf_dir: str
    out_txt_dir: str
    out_jsonl: str


# -----------------------------
# Routes
# -----------------------------
@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/qdrant_count")
def qdrant_count():
    return {
        "collection": getattr(vs, "collection", None),
        "count": vs.count(),
        "dim": emb.dim,
        "model": getattr(emb, "model_name", None),
        "normalize": getattr(emb, "normalize", None),
        "use_reranker": env_bool("USE_RERANKER", "true"),
        "rerank_model": os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base"),
        "query_expansion": env_bool("QUERY_EXPANSION", "true"),
        "query_expansion_n": int(os.getenv("QUERY_EXPANSION_N", "3")),
        "max_context_chars": MAX_CONTEXT_CHARS,
        "top_k_env": DEFAULT_TOP_K,
        "final_k_env": DEFAULT_FINAL_K,
    }


@app.post("/ingest")
def ingest(req: IngestReq):
    parse_folder(req.pdf_dir, req.out_txt_dir)
    n = build_jsonl_from_txt_folder(req.out_txt_dir, req.out_jsonl)

    payloads: List[Dict[str, Any]] = []
    texts: List[str] = []

    with open(req.out_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            payload = dict(obj)
            payloads.append(payload)
            texts.append(obj["text"])

    vectors = emb.embed_passages(texts)
    vs.upsert(vectors=vectors, payloads=payloads)

    return {
        "status": "ok",
        "txt_dir": req.out_txt_dir,
        "jsonl": req.out_jsonl,
        "chunks": n,
        "qdrant_collection": getattr(vs, "collection", None),
        "qdrant_count": vs.count(),
        "embed_model": getattr(emb, "model_name", None),
        "vector_dim": emb.dim,
    }


@app.post("/search")
def search(req: SearchRequest):
    top_k = clamp_int(
        req.top_k,
        default=DEFAULT_TOP_K,
        min_v=1,
        max_v=50,
    )

    query_vec = embed_query(req.query)
    hits = vs.search(query_vec, limit=top_k)

    results = [
        normalize_hit(
            hit,
            preview_chars=req.preview_chars,
            include_full_text=req.include_full_text,
        )
        for hit in hits
    ]

    return {
        "status": "ok",
        "query": req.query,
        "top_k": top_k,
        "results": results,
    }


@app.post("/ask")
def ask(req: AskRequest):
    top_k = clamp_int(
        req.top_k,
        default=DEFAULT_TOP_K,
        min_v=1,
        max_v=50,
    )
    final_k = clamp_int(
        req.final_k,
        default=DEFAULT_FINAL_K,
        min_v=1,
        max_v=20,
    )
    use_reranker = env_bool("USE_RERANKER", "true")

    if final_k > top_k:
        final_k = top_k

    expanded_queries = generate_query_variants(req.question)

    # 多query先扩召回，再统一重排
    per_query_k = max(top_k, 8)
    merged_hits, retrieval_trace = multi_query_search(
        expanded_queries,
        per_query_k=per_query_k,
        preview_chars=req.preview_chars,
    )

    candidate_hits = merged_hits[: max(top_k * 2, top_k)]

    retrieved_candidates = [
        normalize_hit(hit, preview_chars=req.preview_chars, include_full_text=False)
        for hit in candidate_hits[:top_k]
    ]

    if use_reranker:
        reranked_items = rerank_hits(req.question, candidate_hits, final_k)
    else:
        reranked_items = [
            {
                "hit": h,
                "rerank_score": None,
                "rerank_rank": i,
            }
            for i, h in enumerate(candidate_hits[:final_k], start=1)
        ]

    final_contexts = []
    citations = []

    for i, item in enumerate(reranked_items, start=1):
        h = item["hit"]
        rerank_score = item["rerank_score"]

        payload = hit_payload(h)
        text = payload.get("text", "") or ""
        source_id = payload.get("source_id", "unknown")
        title = payload.get("title", source_id)
        section_title = payload.get("section_title", "General")
        chunk_id = payload.get("chunk_id", "unknown")
        char_start = payload.get("char_start")
        char_end = payload.get("char_end")

        final_contexts.append(
            {
                "rank": i,
                "source_id": source_id,
                "title": title,
                "section_title": section_title,
                "chunk_id": chunk_id,
                "char_start": char_start,
                "char_end": char_end,
                "score": round(hit_score(h), 6),
                "rerank_score": round(float(rerank_score), 6) if rerank_score is not None else None,
                "text": text[:MAX_CONTEXT_CHARS],
                "preview": make_preview(text, req.preview_chars),
            }
        )

        citations.append(
            {
                "idx": i,
                "source_id": source_id,
                "title": title,
                "section_title": section_title,
                "chunk_id": chunk_id,
                "char_start": char_start,
                "char_end": char_end,
                "score": round(hit_score(h), 6),
                "rerank_score": round(float(rerank_score), 6) if rerank_score is not None else None,
                "preview": make_preview(text, req.preview_chars),
            }
        )

    prompt = build_prompt(req.question, final_contexts)
    answer = generate_answer(prompt)

    return {
        "status": "ok",
        "question": req.question,
        "answer": answer,
        "top_k": top_k,
        "final_k": final_k,
        "use_reranker": use_reranker,
        "expanded_queries": expanded_queries,
        "retrieval_trace": retrieval_trace,
        "retrieved_candidates": retrieved_candidates,
        "final_contexts": final_contexts,
        "citations": citations,
        "llm_provider": os.getenv("LLM_PROVIDER", "openai"),
        "llm_model": os.getenv("OPENAI_MODEL", os.getenv("OLLAMA_MODEL", "unknown")),
        "embedding_model": getattr(emb, "model_name", None),
        "rerank_model": os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base") if use_reranker else None,
        "max_context_chars": MAX_CONTEXT_CHARS,
    }
