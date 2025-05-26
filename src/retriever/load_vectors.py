import os
import pickle
from langchain_community.vectorstores import FAISS
from langchain_cohere import CohereEmbeddings
from src.retriever.config import EMBEDDING_MODEL


def load_single_document_vector_db(doc_base_name, single_doc_folder):
    embeddings = CohereEmbeddings(model=EMBEDDING_MODEL)
    single_doc_index_path = os.path.join(single_doc_folder, f"{doc_base_name}_index")
    single_doc_embeddings_path = os.path.join(single_doc_folder, f"{doc_base_name}_embeddings.pkl")

    with open(single_doc_embeddings_path, 'rb') as f:
        single_doc = pickle.load(f)

    # Load FAISS vector store from local storage
    single_vector_db = FAISS.load_local(single_doc_index_path, embeddings, allow_dangerous_deserialization=True)

    return single_vector_db, single_doc
