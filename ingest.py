#!/usr/bin/env python3
"""
Lumina — Standalone document ingestion CLI.

Usage:
    python ingest.py                      # Ingest all documents in data/ (skip if index exists)
    python ingest.py --force              # Force re-ingest everything from scratch
    python ingest.py --file path/to/doc  # Ingest a single document incrementally
    python ingest.py --data-dir ./mydata  # Use a custom data directory
"""

import argparse
import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    parser = argparse.ArgumentParser(
        description="Lumina document ingestion utility.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--file",
        metavar="PATH",
        help="Path to a single document to ingest incrementally.",
    )
    parser.add_argument(
        "--data-dir",
        metavar="DIR",
        default="data",
        help="Directory containing documents to ingest (default: data/).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force a full re-ingest even if an index already exists.",
    )
    args = parser.parse_args()

    # Import after arg parsing so --help works without loading TF/Cohere
    from src.retriever.initialise import (
        ingest_all_documents,
        ingest_single_document,
        FAISS_INDEX_PATH,
        EMBEDDINGS_PATH,
    )

    if args.file:
        # Single-file incremental ingest
        file_path = args.file
        if not os.path.isfile(file_path):
            logging.error(f"File not found: '{file_path}'")
            sys.exit(1)
        filename = os.path.basename(file_path)
        logging.info(f"Ingesting single file: '{filename}'")
        num_chunks = ingest_single_document(file_path, filename)
        logging.info(f"Done. {num_chunks} chunks indexed for '{filename}'.")

    elif args.force:
        # Full re-ingest
        if os.path.exists(FAISS_INDEX_PATH):
            import shutil
            shutil.rmtree(FAISS_INDEX_PATH)
        if os.path.exists(EMBEDDINGS_PATH):
            os.remove(EMBEDDINGS_PATH)
        logging.info("Existing index cleared. Running full ingest...")
        ingest_all_documents(args.data_dir)
        logging.info("Full ingest complete.")

    else:
        # Default: ingest all (only if index missing)
        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(EMBEDDINGS_PATH):
            logging.info(
                "Index already exists. Use --force to re-ingest, or --file to add a single document."
            )
        else:
            logging.info(f"No existing index found. Ingesting all documents from '{args.data_dir}'...")
            ingest_all_documents(args.data_dir)
            logging.info("Ingest complete.")


if __name__ == "__main__":
    main()
