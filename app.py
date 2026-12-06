import time
from pathlib import Path

import streamlit as st
from src.config import settings
from src.rag_chain import build_rag_components, format_chat_history, format_docs

# Configure page metadata and wide layout
st.set_page_config(
    page_title="Tobby — Greek Tax & Business Advisor",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_cached_components():
    """Cache the Qdrant retriever and LLM generation chain across Streamlit reruns."""
    return build_rag_components()


def validate_input(text: str) -> tuple[bool, str]:
    """Validate user prompt length and format before invoking the RAG pipeline."""
    cleaned = text.strip()
    if not cleaned:
        return False, "Please enter a non-empty question."
    if len(cleaned) < 3:
        return False, "Your question is too short (minimum 3 characters)."
    if len(cleaned) > 1000:
        return False, f"Your question exceeds the 1,000-character limit ({len(cleaned)} chars)."
    return True, ""


def render_sources(sources: list[dict]):
    """Render an expandable source verification box beneath assistant responses."""
    if not sources:
        return
    with st.expander(f"📚 Verified Legislative Sources ({len(sources)} chunks retrieved)", expanded=False):
        for idx, src in enumerate(sources, start=1):
            st.markdown(f"**{idx}. `{src['source_file']}` — Page {src['page']}**")
            st.caption(src["snippet"])
            if idx < len(sources):
                st.divider()


def profile_stream(stream_iter, stats: dict):
    """Wrap the LLM token stream to measure Time-To-First-Token (TTFT) and Tokens/sec."""
    gen_start = time.perf_counter()
    first_token_time = None
    char_count = 0

    for chunk in stream_iter:
        if chunk:
            if first_token_time is None:
                first_token_time = time.perf_counter()
                stats["ttft"] = first_token_time - gen_start
            char_count += len(chunk)
            yield chunk

    gen_end = time.perf_counter()
    decode_duration = max(gen_end - (first_token_time or gen_start), 1e-6)
    # Approximate token count (~4 characters per token across multilingual Greek/English text)
    est_tokens = max(char_count / 4.0, 1.0)
    stats["tokens_per_sec"] = est_tokens / decode_duration


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_profile" not in st.session_state:
    st.session_state.last_profile = None
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# Load cached RAG components safely
try:
    retriever, generation_chain = get_cached_components()
except Exception as e:
    st.error(f"⚠️ Service Initialization Error: {e}")
    st.stop()

# --- SIDEBAR ---
with st.sidebar:
    st.header("⚖️ Tobby Advisory")
    st.caption("Grounded Greek Tax, Corporate & Social Security RAG Assistant")

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_profile = None
        st.session_state.pending_prompt = None
        st.rerun()

    st.divider()

    # Indexed Knowledge Base indicator
    st.subheader("📂 Indexed Knowledge Base")
    raw_dir = Path(settings.raw_data_dir)
    pdf_files = sorted(raw_dir.glob("*.pdf")) if raw_dir.exists() else []
    if pdf_files:
        for pdf in pdf_files:
            st.markdown(f"- 📄 `{pdf.name}`")
    else:
        st.caption("Connected to Qdrant collection.")

    st.divider()

    # Live Profiling Metrics
    st.subheader("⚡ Performance Profiling")
    prof = st.session_state.last_profile
    col1, col2 = st.columns(2)
    with col1:
        ttft_str = f"{prof['ttft']:.2f}s" if prof else "—"
        st.metric("TTFT", ttft_str)
        tps_str = f"{prof['tokens_per_sec']:.1f} t/s" if prof else "—"
        st.metric("Throughput", tps_str)
    with col2:
        lat_str = f"{prof['total_latency']:.2f}s" if prof else "—"
        st.metric("Total Latency", lat_str)
        ret_str = f"{prof['retrieval_ms']:.0f} ms" if prof else f"Top-{settings.retrieval_k}"
        st.metric("Retrieval (GPU)", ret_str)

    st.divider()

    # Responsible AI / Human-in-the-Loop Notice
    st.info(
        "**Human-in-the-Loop Notice:** Tobby provides informational guidance strictly grounded in indexed Greek legislation. "
        "Always verify critical tax or legal filings with a certified accountant or legal counsel."
    )

# --- MAIN HEADER ---
st.markdown(":orange[**Qdrant Vector RAG**] • :blue[**Multilingual (GR / EN)**] • :green[**Grounded Citations**]")
st.title("⚖️ Tobby — Greek Tax & Business Advisor")
st.caption("Ask in Greek or English. Tobby retrieves exact legislative articles and cites file names and page numbers.")
st.divider()

# --- QUICK-START PROMPTS (shown when chat is empty) ---
if not st.session_state.messages:
    st.subheader("💡 Suggested Questions")
    q_col1, q_col2, q_col3 = st.columns(3)
    sample_questions = [
        "Ποιοι είναι οι συντελεστές ασφαλιστικών εισφορών για ελεύθερους επαγγελματίες;",
        "What are the main differences between IKE, OE, and AE corporate structures?",
        "Πώς φορολογείται το εισόδημα από ενοίκια φυσικών προσώπων;",
    ]
    for col, sample in zip([q_col1, q_col2, q_col3], sample_questions):
        with col:
            if st.button(sample, use_container_width=True):
                st.session_state.pending_prompt = sample
                st.rerun()

# --- CHAT HISTORY DISPLAY ---
for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "🏛️"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"])

# --- INPUT HANDLING (from chat_input OR quick-start button) ---
typed_input = st.chat_input("Ask a question about Greek taxes, corporate forms, or social security...")
user_input = typed_input or st.session_state.pending_prompt
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None

if user_input is not None:
    is_valid, error_msg = validate_input(user_input)
    if not is_valid:
        st.warning(f"⚠️ {error_msg}")
    else:
        history_text = format_chat_history(st.session_state.messages)

        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar="🏛️"):
            try:
                total_start = time.perf_counter()
                with st.spinner("Searching Greek legislative database..."):
                    ret_start = time.perf_counter()
                    retrieved_docs = retriever.invoke(user_input)
                    retrieval_ms = (time.perf_counter() - ret_start) * 1000.0
                    context_text = format_docs(retrieved_docs)

                stream_stats = {"ttft": 0.0, "tokens_per_sec": 0.0}
                raw_stream = generation_chain.stream(
                    {
                        "context": context_text,
                        "question": user_input,
                        "chat_history": history_text,
                    }
                )
                response = st.write_stream(profile_stream(raw_stream, stream_stats))
                total_elapsed = time.perf_counter() - total_start

                st.session_state.last_profile = {
                    "ttft": stream_stats["ttft"],
                    "tokens_per_sec": stream_stats["tokens_per_sec"],
                    "total_latency": total_elapsed,
                    "retrieval_ms": retrieval_ms,
                }

                # Prepare clean source metadata for the UI expander
                sources_payload = [
                    {
                        "source_file": doc.metadata.get("source_file", "Unknown"),
                        "page": doc.metadata.get("page", "?"),
                        "snippet": doc.page_content[:260].replace("\n", " ") + "...",
                    }
                    for doc in retrieved_docs
                ]
                render_sources(sources_payload)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response,
                        "sources": sources_payload,
                    }
                )
                # Refresh sidebar profiling metrics cleanly
                st.rerun()

            except Exception:
                st.error(
                    "⚠️ Temporary Service Issue: Tobby could not reach the AI model right now (rate limit or network timeout). "
                    "Please wait a few seconds and try again."
                )