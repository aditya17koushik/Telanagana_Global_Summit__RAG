import time

import streamlit as st

from rag.generation import MAX_QUESTION_CHARS, extract_cited_pages
from rag.pipeline import RagPipeline, ask, build_pipeline

MAX_REQUESTS = 10  # per session
WINDOW_SECONDS = 60
MAX_HISTORY = 20
EXAMPLES = [
    "Which sector had the most investment?",
    "What are the CURE, PURE and RARE zones?",
    "What was announced about Harvard?",
    "How many jobs did the automobile sector create?",
]

st.set_page_config(page_title="Telangana Summit Q&A", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner="Loading index and models...")
def get_pipeline() -> RagPipeline:
    return build_pipeline()


def requests_left() -> int:
    """Per-session rate limit to control API cost."""
    now = time.time()
    recent = [t for t in st.session_state.get("calls", []) if now - t < WINDOW_SECONDS]
    st.session_state["calls"] = recent
    return MAX_REQUESTS - len(recent)


def render_sources(docs) -> None:
    st.markdown("**Supporting chunks**")
    for d in docs:
        m = d.metadata
        score = float(m.get("rerank_score", 0.0))
        with st.expander(f"Page {m['page']} · chunk {m['chunk_id']} · relevance {score:.0%}"):
            st.progress(min(max(score, 0.0), 1.0))
            st.text(d.page_content)  # plain text, never rendered as markup


def render_message(msg: dict) -> None:
    if msg["role"] == "user":
        st.text(msg["content"])  # plain text: user input is never rendered as markdown
        return

    st.markdown(msg["content"])
    for warning in msg.get("warnings", []):
        st.warning(warning)
    pages = extract_cited_pages(msg["content"])
    if pages:
        st.caption("📄 Cited: " + " · ".join(f"p. {p}" for p in pages))
    if msg.get("docs"):
        render_sources(msg["docs"])


# ---------- State ----------
st.session_state.setdefault("messages", [])

# ---------- Sidebar ----------
with st.sidebar:
    st.header("About")
    st.write(
        "Ask questions about the **Invest Telangana Global Summit 2026 Report**. "
        "Answers use only the report and cite page numbers."
    )

    st.subheader("Try an example")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state["pending"] = example

    st.subheader("Settings")
    top_n = st.slider("Chunks to retrieve", min_value=3, max_value=8, value=5)

    if st.button("Clear chat", use_container_width=True):
        st.session_state["messages"] = []

    st.caption(f"Requests left this minute: {requests_left()}/{MAX_REQUESTS}")
    st.caption("Each question is answered on its own; follow-ups don't use earlier turns.")

# ---------- Header ----------
st.title("📄 Invest Telangana Global Summit 2026")
st.caption("Hybrid search (semantic + keyword), reranked, with page citations.")

try:
    pipeline = get_pipeline()
except FileNotFoundError:
    st.error("No index found. Run `python -m rag.vectorstore` first, then reload.")
    st.stop()
except (ValueError, EnvironmentError, RuntimeError) as exc:
    st.error(f"Setup problem: {exc}")
    st.stop()

# ---------- History ----------
if not st.session_state["messages"]:
    st.info("Ask a question below, or pick an example from the sidebar.")

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        render_message(msg)

# ---------- New question ----------
typed = st.chat_input("Ask about the report...", max_chars=MAX_QUESTION_CHARS)
question = st.session_state.pop("pending", None) or typed

if question:
    user_msg = {"role": "user", "content": question}
    st.session_state["messages"].append(user_msg)
    with st.chat_message("user"):
        render_message(user_msg)

    with st.chat_message("assistant"):
        if requests_left() <= 0:
            st.warning("Too many requests. Please wait a minute and try again.")
        else:
            st.session_state["calls"].append(time.time())
            try:
                with st.spinner("Searching and answering..."):
                    result = ask(pipeline, question, top_n=top_n)
            except ValueError as exc:  # bad input or blocked (GuardrailViolation)
                st.warning(str(exc))
            except RuntimeError as exc:  # retrieval / LLM failure
                st.error(str(exc))
            else:
                reply = {
                    "role": "assistant",
                    "content": result.answer,
                    "docs": result.docs,
                    "warnings": result.warnings,
                }
                render_message(reply)
                st.session_state["messages"].append(reply)

    st.session_state["messages"] = st.session_state["messages"][-MAX_HISTORY:]