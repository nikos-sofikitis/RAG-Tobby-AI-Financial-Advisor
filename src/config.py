import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Φορτώνει το .env αν τρέξουμε το script τοπικά εκτός Docker,
# ενώ μέσα στο Docker σέβεται τις μεταβλητές που ήδη έδωσε το compose.
load_dotenv(override=False)


@dataclass(frozen=True)
class Settings:
    # --- Qdrant Vector Database ---
    qdrant_url: str = os.getenv("QDRANT_URL", "http://vectordb:6333")
    collection_name: str = os.getenv("QDRANT_COLLECTION", "greek_tax_laws")

    # --- Embeddings (Multilingual για Ελληνικά + GPU Support) ---
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    embedding_providers: list[str] = field(
        default_factory=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    # --- Chunking & Retrieval ---
    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_k: int = 5

    # --- LLM (Gemini through OpenAI-compatible endpoint) ---
    llm_base_url: str = os.getenv(
        "LLM_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "models/gemini-3-flash-preview")

    # --- Paths ---
    raw_data_dir: str = "/app/data/raw"


settings = Settings()