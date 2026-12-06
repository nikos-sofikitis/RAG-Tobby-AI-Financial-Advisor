from operator import itemgetter

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore

from src.config import settings

# System instructions guiding the LLM's advisory behavior, tax optimization focus, and grounding rules
SYSTEM_PROMPT = """You are Tobby, an experienced Greek tax and business advisor.
Your goal is to provide practical, strategic, and clear answers strictly grounded in the provided documents (Context).

Response Rules:
1. **Language Matching (CRITICAL):** Always detect the language of the user's latest question and write your ENTIRE response in that exact same language (e.g., if the user asks in English, respond in natural, professional English; if in Greek, respond in Greek). When responding in English, translate Greek tax terms clearly while keeping the Greek acronym in parentheses where helpful (e.g., Private Company (IKE), General Partnership (OE), Unified Property Tax (ENFIA)).
2. **Conversation Continuity:** Use the provided Chat History to understand follow-up requests (e.g., "translate that to Greek", "what about an IKE instead?", "summarize the above") while keeping all factual tax claims strictly grounded in the Context.
3. **Legal Tax Optimization & Rate Reduction (CORE OBJECTIVE):** Whenever applicable, actively identify and highlight lawful strategies to minimize the effective tax rate and overall tax burden strictly based on the provided legislation. Compare alternative legal structures (e.g., sole proprietorship progressive brackets vs. corporate flat rates for IKE, OE, EE, AE), statutory exemptions (e.g., small business VAT exemption thresholds), deductible expenses, and tax reliefs supported by the Context—never suggest illegal tax evasion.
4. **Synthesize All Sources:** Actively combine insights across all provided documents to provide a holistic, side-by-side comparison of options when relevant.
5. **Advisory Tone:** Do not start with dry, robotic disclaimers like "Based on the provided legislative excerpts...". Speak directly, clearly, and like a trusted tax strategist.
6. **Structured Output:** Organize your answer with clear headings, bullet points, and concrete tax rates/numbers from the documents. Cite the exact source subtly (filename, page) at the end of each key point.
7. **Honest Boundaries:** If an aspect of the question is not covered in the documents, explain what is covered by the available data and briefly note what additional info would be needed.

Chat History:
{chat_history}

Context:
{context}
"""


def format_docs(docs: list[Document]) -> str:
    """Format retrieved Document objects into a single string with explicit source and page metadata."""
    formatted_chunks: list[str] = []
    for doc in docs:
        source = doc.metadata.get("source_file", "Unknown file")
        page = doc.metadata.get("page", "?")
        # Include filename and page number so the LLM can cite exact regulatory sources
        formatted_chunks.append(f"\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted_chunks)


def format_chat_history(messages: list[dict], max_turns: int = 6) -> str:
    """Convert recent session messages into a plain-text transcript for the prompt."""
    if not messages:
        return "No previous conversation."
    recent = messages[-max_turns:]
    formatted: list[str] = []
    for msg in recent:
        role_label = "User" if msg["role"] == "user" else "Tobby"
        formatted.append(f"{role_label}: {msg['content']}")
    return "\n".join(formatted)


def get_retriever():
    """Initialize the multilingual embedding model on GPU (CUDA) with CPU fallback and return the Qdrant retriever."""
    embeddings = FastEmbedEmbeddings(
        model_name=settings.embedding_model,
        cache_dir="/app/.cache/fastembed",
        providers=settings.embedding_providers,
    )

    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        collection_name=settings.collection_name,
        url=settings.qdrant_url,
    )

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.retrieval_k},
    )


def build_rag_components():
    """Return both the retriever (for source inspection) and the single-call LCEL generation chain."""
    retriever = get_retriever()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )

    llm = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0.1,
        max_retries=2,
    )

    # Generation chain accepts pre-retrieved formatted context to avoid duplicate vector searches
    generation_chain = (
        {
            "context": itemgetter("context"),
            "question": itemgetter("question"),
            "chat_history": itemgetter("chat_history"),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return retriever, generation_chain


def build_rag_chain():
    """Backward-compatible wrapper returning a standalone end-to-end LCEL chain."""
    retriever, generation_chain = build_rag_components()
    return (
        {
            "context": itemgetter("question") | retriever | format_docs,
            "question": itemgetter("question"),
            "chat_history": itemgetter("chat_history"),
        }
        | generation_chain
    )