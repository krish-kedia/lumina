import logging
import os
import shutil
import uuid

import dotenv
import uvicorn
from cachetools import TTLCache

# Centralised logging — must run before src imports
from logging_config import setup_logging
setup_logging()

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from src.retriever.initialise import vector_db, ingest_single_document
from src.models.rag_models import (
    QueryInput,
    QueryOutput,
    SelectInput,
    SelectOutput,
    MessageInput,
    MessageOutput,
    UploadOutput,
)
from src.retriever.create_retriever import CreateRetriever
from src.utils.documentInfo import documentInfo
from src.chains.document_qa_chain import DocumentQAChain

dotenv.load_dotenv()

app = FastAPI(
    title="Lumina API",
    description="AI-powered document intelligence platform.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever_instance = CreateRetriever(vector_db)
retriever = retriever_instance.get_retriever()

# TTL cache: max 100 sessions, each expires after 1 hour of inactivity
chat_sessions: TTLCache = TTLCache(maxsize=100, ttl=3600)

DATA_FOLDER = "data"
ALLOWED_EXTENSIONS = {".pdf", ".csv"}
MAX_FILE_SIZE_MB = 20

PORT = 8000


async def invoke_retriever(query: str):
    if query:
        return await retriever.ainvoke(query)
    return "There seems to be some issue with this query — please try again."


@app.get("/healthcheck", summary="Health check")
async def get_status():
    logging.info("Health check called")
    return {"status": "running", "service": "Lumina API"}


@app.post("/search", response_model=QueryOutput, summary="Search across all documents")
async def search_documents(query: QueryInput) -> QueryOutput:
    try:
        search_response = await invoke_retriever(query.input)
        response_message = search_response[0].page_content
        doc_list = [doc.metadata for doc in search_response]
        return QueryOutput(message=response_message, documents=doc_list, info=documentInfo)
    except Exception as e:
        logging.error(f"Error in /search: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/select", response_model=SelectOutput, summary="Select a document and open a chat session")
async def select_document(query: SelectInput) -> SelectOutput:
    try:
        session_id = str(uuid.uuid4())
        chat_sessions[session_id] = DocumentQAChain(retriever, query.document_title)
        logging.info(f"New session created: {session_id} for document '{query.document_title}'")
        return SelectOutput(message="Document selected successfully.", session_id=session_id)
    except Exception as e:
        logging.error(f"Error in /select: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/message", response_model=MessageOutput, summary="Send a chat message to the selected document")
async def message_document(query: MessageInput) -> MessageOutput:
    try:
        if query.session_id not in chat_sessions:
            raise HTTPException(status_code=404, detail="Session ID not found or expired.")
        doc_chain: DocumentQAChain = chat_sessions[query.session_id]
        response = doc_chain.invoke_chain(query.query)
        return MessageOutput(response=response)
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Error in /message: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload", response_model=UploadOutput, summary="Upload a document and index it")
async def upload_document(file: UploadFile = File(...)) -> UploadOutput:
    """
    Accept a PDF or CSV file, persist it to the data/ folder, and
    incrementally index it into the global FAISS vector store.
    """
    filename = file.filename or "uploaded_file"
    ext = os.path.splitext(filename)[1].lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Only PDF and CSV files are accepted.",
        )

    # Read and check file size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Maximum allowed size is {MAX_FILE_SIZE_MB} MB.",
        )

    os.makedirs(DATA_FOLDER, exist_ok=True)
    dest_path = os.path.join(DATA_FOLDER, filename)

    # Save file to disk
    with open(dest_path, "wb") as f:
        f.write(content)

    logging.info(f"File saved to '{dest_path}' ({size_mb:.2f} MB). Starting indexing...")

    try:
        num_chunks = ingest_single_document(dest_path, filename)
    except Exception as e:
        # Clean up if indexing failed
        if os.path.exists(dest_path):
            os.remove(dest_path)
        logging.error(f"Indexing failed for '{filename}': {e}")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")

    return UploadOutput(
        filename=filename,
        status="indexed",
        num_chunks_indexed=num_chunks,
    )


if __name__ == "__main__":
    logging.info(f"Starting Lumina API on port {PORT}")
    uvicorn.run(app, host="0.0.0.0", port=PORT)
