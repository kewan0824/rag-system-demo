import json
from pathlib import Path

import requests
import streamlit as st

API_BASE = "http://localhost:8000"
ASK_URL = f"{API_BASE}/ask"
STATUS_URL = f"{API_BASE}/qdrant_count"
QUESTIONS_PATH = Path("eval/dataset/questions.json")

st.set_page_config(page_title="Legal & Financial RAG Demo", layout="wide")


# -------------------------
# Helpers
# -------------------------
def load_example_questions():
    if QUESTIONS_PATH.exists():
        try:
            with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)

            questions = []
            seen = set()

            for item in data:
                q = item.get("question")
                if isinstance(q, str):
                    q = q.strip()
                    if q and q not in seen:
                        seen.add(q)
                        questions.append(q)

            if questions:
                return questions
        except Exception:
            pass

    return [
        "What risks are associated with Apple's global supply chain?",
        "What rights does Microsoft obtain over user content?",
        "What did the Supreme Court rule about accessing CSLI records?",
        "Why does CSLI raise privacy concerns?",
    ]


def get_backend_status():
    try:
        resp = requests.get(STATUS_URL, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


def format_metric_value(v):
    if v is None:
        return "N/A"
    return str(v)


def render_evidence_card(title, item):
    source_id = item.get("source_id", "N/A")
    section_title = item.get("section_title", "N/A")
    chunk_id = item.get("chunk_id", "N/A")
    score = item.get("score", None)
    rerank_score = item.get("rerank_score", None)
    preview = item.get("preview", "")

    score_text = f"{score:.4f}" if isinstance(score, (int, float)) else "N/A"
    rerank_text = ""
    if isinstance(rerank_score, (int, float)):
        rerank_text = f"<br><b>Rerank score:</b> {rerank_score:.4f}"

    st.markdown(
        f"""
        <div style="
            border:1px solid #e6e6e6;
            border-radius:12px;
            padding:16px;
            margin-bottom:12px;
            background-color:white;
        ">
        <b>{title}</b><br><br>
        <b>Source:</b> {source_id}<br>
        <b>Section:</b> {section_title}<br>
        <b>Chunk:</b> {chunk_id}<br>
        <b>Vector score:</b> {score_text}
        {rerank_text}<br><br>
        {preview}
        </div>
        """,
        unsafe_allow_html=True,
    )


# -------------------------
# Load status + example questions
# -------------------------
status = get_backend_status()
example_questions = load_example_questions()

backend_reranker = status.get("use_reranker", True)
backend_embedding = status.get("model", "N/A")
backend_collection = status.get("collection", "N/A")
backend_dim = status.get("dim", "N/A")
backend_count = status.get("count", "N/A")
backend_rerank_model = status.get("rerank_model", "N/A")
backend_topk = status.get("top_k_env", 10)
backend_finalk = status.get("final_k_env", 5)


# -------------------------
# Session state
# -------------------------
if "selected_question" not in st.session_state:
    st.session_state.selected_question = example_questions[0] if example_questions else ""

if "question_text" not in st.session_state:
    st.session_state.question_text = st.session_state.selected_question


# -------------------------
# Sidebar
# -------------------------
def on_example_change():
    st.session_state.question_text = st.session_state.selected_question


with st.sidebar:
    st.title("⚙️ Query Settings")

    st.selectbox(
        "Example Questions",
        example_questions,
        key="selected_question",
        on_change=on_example_change,
    )

    st.text_area(
        "Question",
        key="question_text",
        height=140,
    )

    top_k = st.slider("Top-K Retrieval", 1, 20, int(backend_topk))
    final_k = st.slider("Final-K Contexts", 1, 10, int(min(backend_finalk, 10)))

    st.checkbox("Use Reranker", value=backend_reranker, disabled=True)
    st.caption("Reranker is controlled by the backend configuration.")

    run_button = st.button("🚀 Run Query", use_container_width=True)

    st.markdown("---")
    st.subheader("System Info")
    st.markdown(f"**Embedding model:** {backend_embedding}")
    st.markdown(f"**Reranker model:** {backend_rerank_model}")
    st.markdown(f"**Collection:** {backend_collection}")
    st.markdown(f"**Vector dimension:** {backend_dim}")
    st.markdown(f"**Indexed chunks:** {backend_count}")


# -------------------------
# Header
# -------------------------
st.title("Legal & Financial RAG Demo")
st.markdown("An end-to-end retrieval-augmented system for legal and financial documents.")
st.markdown("**Pipeline:** Query → Embedding → Retrieval → Reranking → Grounded Answer")


# -------------------------
# Main layout
# -------------------------
left_col, right_col = st.columns([2.3, 1.1])

data = None
error = None

if run_button:
    try:
        with st.spinner("Retrieving and generating answer..."):
            response = requests.post(
                ASK_URL,
                json={
                    "question": st.session_state.question_text,
                    "top_k": top_k,
                    "final_k": final_k,
                    "preview_chars": 300,
                },
                timeout=300,
            )
            response.raise_for_status()
            data = response.json()
    except Exception as e:
        error = str(e)


# -------------------------
# Left: Answer + Evidence
# -------------------------
with left_col:
    st.subheader("📌 Grounded Answer")

    if error:
        st.error(f"Query failed: {error}")

    elif data:
        st.markdown(
            f"""
            <div style="
                background-color:#f8f9fb;
                padding:20px;
                border-radius:14px;
                border:1px solid #e6e6e6;
                font-size:16px;
                line-height:1.8;
                min-height:180px;
            ">
            {data.get("answer", "No answer returned.")}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### 📚 Supporting Evidence")

        tab1, tab2, tab3 = st.tabs(["Initial Retrieval", "Final Contexts", "Citations"])

        with tab1:
            candidates = data.get("retrieved_candidates", [])
            if candidates:
                for i, item in enumerate(candidates, start=1):
                    render_evidence_card(f"Retrieved {i}", item)
            else:
                st.info("No initial retrieval candidates returned.")

        with tab2:
            contexts = data.get("final_contexts", [])
            if contexts:
                for i, item in enumerate(contexts, start=1):
                    render_evidence_card(f"Context {i}", item)
            else:
                st.info("No final contexts returned.")

        with tab3:
            citations = data.get("citations", [])
            if citations:
                for i, item in enumerate(citations, start=1):
                    render_evidence_card(f"Citation {i}", item)
            else:
                st.info("No citations returned.")

    else:
        st.markdown(
            """
            <div style="
                background-color:#f8f9fb;
                padding:20px;
                border-radius:14px;
                border:1px solid #e6e6e6;
                font-size:16px;
                line-height:1.8;
                min-height:180px;
            ">
            Run a query to generate a grounded answer from the indexed legal and financial documents.
            The answer will be supported by retrieved evidence and transparent citation traces.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### 📚 Supporting Evidence")
        st.info("Retrieved evidence, reranked contexts, and citations will appear here after you run a query.")


# -------------------------
# Right: Run Summary
# -------------------------
with right_col:
    st.subheader("📊 Run Summary")

    if data:
        topk_val = data.get("top_k", top_k)
        finalk_val = data.get("final_k", final_k)
        llm_val = data.get("llm_model", "N/A")
        emb_val = data.get("embedding_model", backend_embedding)
    else:
        topk_val = top_k
        finalk_val = final_k
        llm_val = "N/A"
        emb_val = backend_embedding

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Top-K", format_metric_value(topk_val))
    with c2:
        st.metric("Final-K", format_metric_value(finalk_val))

    c3, c4 = st.columns(2)
    with c3:
        st.metric("LLM", format_metric_value(llm_val))
    with c4:
        st.metric("Embedding", format_metric_value(emb_val))