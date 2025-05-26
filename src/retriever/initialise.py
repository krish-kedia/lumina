import os
import pickle
import logging
from langchain_community.vectorstores import FAISS
from langchain_core.documents.base import Document
from langchain_community.document_loaders import CSVLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from src.retriever.config import EMBEDDING_MODEL

FAISS_INDEX_PATH = "faiss_index_store"
EMBEDDINGS_PATH = "embeddings_store.pkl"
SINGLE_DOC_FOLDER = "single_docs"
DATA_FOLDER = "data"


def get_embeddings() -> CohereEmbeddings:
    return CohereEmbeddings(model=EMBEDDING_MODEL)


def load_and_process_pdf(file_path: str):
    loader = PyPDFLoader(file_path)
    return loader.load_and_split()


def load_and_process_csv(file_path: str):
    loader = CSVLoader(file_path)
    return loader.load()


def parse_page_content(page_content: str) -> dict:
    content_dict = {}
    for line in page_content.split("\n"):
        if ":" in line:
            key, value = line.split(":", 1)
            content_dict[key.strip()] = value.strip()
    return content_dict


def _chunk_documents(pages, filename: str, text_splitter) -> list[Document]:
    """Convert raw loaded pages into chunked Document objects with source metadata."""
    chunks = []
    for doc in pages:
        if filename.endswith(".csv"):
            content_dict = parse_page_content(doc.page_content)
            doc.page_content = content_dict.get("Answer", doc.page_content)
        raw_chunks = text_splitter.split_text(doc.page_content)
        for chunk in raw_chunks:
            meta = dict(doc.metadata)
            meta["source"] = filename
            chunks.append(Document(page_content=chunk, metadata=meta))
    return chunks


def _save_single_doc_index(filename: str, chunks: list[Document], embeddings: CohereEmbeddings):
    """Build and persist a per-document FAISS index."""
    os.makedirs(SINGLE_DOC_FOLDER, exist_ok=True)
    doc_base = os.path.splitext(filename)[0]
    index_path = os.path.join(SINGLE_DOC_FOLDER, f"{doc_base}_index")
    pkl_path = os.path.join(SINGLE_DOC_FOLDER, f"{doc_base}_embeddings.pkl")

    single_vector_db = FAISS.from_documents(chunks, embeddings)
    single_vector_db.save_local(index_path)
    with open(pkl_path, "wb") as f:
        pickle.dump(chunks, f)
    logging.info(f"Saved per-document index for '{filename}' ({len(chunks)} chunks)")


def ingest_all_documents(data_folder: str = DATA_FOLDER) -> FAISS:
    """
    Full ingest: embed all documents in data_folder from scratch.
    Called only when no existing index is found.
    """
    logging.info("No existing FAISS index found — ingesting all documents from scratch.")
    embeddings = get_embeddings()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    all_chunks: list[Document] = []

    os.makedirs(SINGLE_DOC_FOLDER, exist_ok=True)

    for filename in os.listdir(data_folder):
        file_path = os.path.join(data_folder, filename)
        if filename.endswith(".pdf"):
            pages = load_and_process_pdf(file_path)
        elif filename.endswith(".csv"):
            pages = load_and_process_csv(file_path)
        else:
            continue

        chunks = _chunk_documents(pages, filename, text_splitter)
        all_chunks.extend(chunks)
        _save_single_doc_index(filename, chunks, embeddings)

    if not all_chunks:
        logging.warning("No documents found in data folder. Creating empty index.")
        # Create a placeholder document so FAISS doesn't crash on empty input
        all_chunks = [Document(page_content="placeholder", metadata={"source": "none"})]

    vector_db = FAISS.from_documents(all_chunks, embeddings)
    vector_db.save_local(FAISS_INDEX_PATH)
    with open(EMBEDDINGS_PATH, "wb") as f:
        pickle.dump(all_chunks, f)

    logging.info(f"Full ingest complete. Total chunks: {len(all_chunks)}")
    return vector_db


def ingest_single_document(file_path: str, filename: str) -> int:
    """
    Incrementally add a single new document to the existing global FAISS index.
    Also creates a per-document sub-index for focused chat.
    Returns the number of chunks indexed.
    """
    global vector_db

    logging.info(f"Incrementally ingesting new document: '{filename}'")
    embeddings = get_embeddings()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    if filename.endswith(".pdf"):
        pages = load_and_process_pdf(file_path)
    elif filename.endswith(".csv"):
        pages = load_and_process_csv(file_path)
    else:
        raise ValueError(f"Unsupported file type: {filename}")

    chunks = _chunk_documents(pages, filename, text_splitter)

    # Add to global index
    vector_db.add_documents(chunks)
    vector_db.save_local(FAISS_INDEX_PATH)

    # Update pickled document list
    if os.path.exists(EMBEDDINGS_PATH):
        with open(EMBEDDINGS_PATH, "rb") as f:
            existing_docs = pickle.load(f)
    else:
        existing_docs = []
    existing_docs.extend(chunks)
    with open(EMBEDDINGS_PATH, "wb") as f:
        pickle.dump(existing_docs, f)

    # Save per-document index
    _save_single_doc_index(filename, chunks, embeddings)

    logging.info(f"Incremental ingest complete for '{filename}': {len(chunks)} chunks added.")
    return len(chunks)


def get_or_create_vector_db() -> FAISS:
    """
    Load FAISS index from disk if it exists; otherwise run a full ingest.
    This is the only entry point that should be called at startup.
    """
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(EMBEDDINGS_PATH):
        logging.info("Loading existing FAISS index from disk.")
        embeddings = get_embeddings()
        db = FAISS.load_local(
            FAISS_INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        return db
    else:
        return ingest_all_documents()


# Module-level singleton — loaded once at import time (no re-ingestion)
os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(SINGLE_DOC_FOLDER, exist_ok=True)
vector_db = get_or_create_vector_db()
