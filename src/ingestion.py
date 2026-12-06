import re
import uuid
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src.config import settings


def clean_legal_text(raw_text: str) -> str:
    """Καθαρίζει περιττά κενά διατηρώντας τις αλλαγές παραγράφων (\n) για τον splitter."""
    # Συμπτύσσει πολλαπλά κενά ή tabs σε ένα κενό
    text = re.sub(r"[ \t]+", " ", raw_text)
    # Περιορίζει τις 3+ συνεχόμενες κενές γραμμές σε 2 ώστε να διατηρείται η δομή των παραγράφων
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_and_split_pdfs(raw_dir: Path) -> list[Document]:
    """Φορτώνει τα PDFs, καθαρίζει το κείμενο και τα χωρίζει σε chunks με metadata."""
    # Εντοπίζει όλα τα PDF αρχεία στον φάκελο data/raw ταξινομημένα αλφαβητικά
    pdf_files = sorted(raw_dir.glob("*.pdf"))
    if not pdf_files:
        return []

    # Αρχικοποιεί τον αναδρομικό splitter (900 chars με 150 overlap από το config.py)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[Document] = []

    for pdf_path in pdf_files:
        print(f"Φόρτωση αρχείου: {pdf_path.name}...")
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        cleaned_pages: list[Document] = []
        for page_doc in pages:
            text = clean_legal_text(page_doc.page_content)
            # Αγνοεί κενές σελίδες ή σελίδες χωρίς εξαγώγιμο κείμενο
            if not text:
                continue

            # Μετατροπή από 0-indexed (0, 1, 2...) σε 1-indexed (1, 2, 3...) για ακριβείς παραπομπές
            page_num = int(page_doc.metadata.get("page", 0)) + 1
            cleaned_pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_file": pdf_path.name,
                        "page": page_num,
                    },
                )
            )

        # Χωρίζει τις καθαρισμένες σελίδες σε μικρότερα chunks διατηρώντας τα metadata (αρχείο & σελίδα)
        chunks = splitter.split_documents(cleaned_pages)
        print(f"  -> {len(cleaned_pages)} σελίδες χωρίστηκαν σε {len(chunks)} chunks.")
        all_chunks.extend(chunks)

    return all_chunks


def build_deterministic_ids(chunks: list[Document]) -> list[str]:
    """Παράγει σταθερά UUIDs ανά αρχείο ώστε αν ξανατρέξει το script να μην γίνουν διπλότυπα."""
    ids: list[str] = []
    per_file_counter: dict[str, int] = {}

    for doc in chunks:
        src = doc.metadata["source_file"]
        idx = per_file_counter.get(src, 0)
        per_file_counter[src] = idx + 1

        # Δημιουργεί μοναδικό κλειδί ανά αρχείο, σελίδα και αύξοντα αριθμό chunk (idempotent upsert)
        key = f"{src}:p{doc.metadata['page']}:idx{idx}"
        ids.append(str(uuid.uuid5(uuid.NAMESPACE_DNS, key)))
    return ids


def run_ingestion() -> None:
    """Κύρια ροή ETL: Φόρτωση PDFs -> Chunking -> GPU Embeddings -> Αποθήκευση στο Qdrant."""
    raw_dir = Path(settings.raw_data_dir)
    chunks = load_and_split_pdfs(raw_dir)

    if not chunks:
        print(f"Δεν βρέθηκαν PDF με κείμενο στον φάκελο {raw_dir}")
        return

    # Αρχικοποίηση του FastEmbed με προτεραιότητα στον CUDAExecutionProvider (NVIDIA RTX 5050 GPU)
    # και αυτόματο fallback σε CPUExecutionProvider αν εκτελεστεί σε περιβάλλον χωρίς GPU
    print(
        f"Αρχικοποίηση embedding model: {settings.embedding_model} "
        f"με providers={settings.embedding_providers}..."
    )
    embeddings = FastEmbedEmbeddings(
        model_name=settings.embedding_model,
        providers=settings.embedding_providers,
    )

    # Βρίσκουμε δυναμικά τη διάσταση του vector (384 για το συγκεκριμένο multilingual μοντέλο)
    vector_size = len(embeddings.embed_query("έλεγχος διάστασης"))

    # Σύνδεση με το Qdrant service μέσω του εσωτερικού δικτύου Docker (data-net)
    client = QdrantClient(url=settings.qdrant_url)
    existing_collections = {c.name for c in client.get_collections().collections}

    # Δημιουργία του collection με Cosine Similarity αν δεν υπάρχει ήδη
    if settings.collection_name not in existing_collections:
        client.create_collection(
            collection_name=settings.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        print(f"Δημιουργήθηκε το collection '{settings.collection_name}' (dim={vector_size})")

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=settings.collection_name,
        embedding=embeddings,
    )

    # Παραγωγή ντετερμινιστικών IDs και αποθήκευση (upsert) των vectors στη βάση
    chunk_ids = build_deterministic_ids(chunks)
    print(f"Αποθήκευση {len(chunks)} chunks στο Qdrant...")
    vector_store.add_documents(documents=chunks, ids=chunk_ids)

    # Επιβεβαίωση συνολικού πλήθους αποθηκευμένων διανυσμάτων
    info = client.get_collection(settings.collection_name)
    print(f"Ολοκληρώθηκε! Συνολικά vectors στη βάση: {info.points_count}")


if __name__ == "__main__":
    run_ingestion()