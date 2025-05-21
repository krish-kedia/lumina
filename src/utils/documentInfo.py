"""
Lumina — Document metadata extraction.

Extracts keywords and classifies documents using TF-IDF + SVM.
No heavy neural-network dependencies required.
"""

import os
import logging

import numpy as np
import pandas as pd
import pypdf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

logger = logging.getLogger(__name__)

# ── Lightweight document classifier (TF-IDF + linear SVM) ────────────────────

_LABELS = ["Finance", "Technical", "FAQ", "HR", "Design", "Security", "Legal"]

_TRAINING_TEXTS = [
    "Stock market trends financial news revenue budget investment portfolio",
    "Latest technical research methods algorithms software engineering code",
    "Frequently asked questions help support answers user guide",
    "Human resources policies employee management recruitment benefits payroll",
    "Graphic design trends tutorials UI UX colour typography visual",
    "Cybersecurity threats prevention firewall encryption vulnerability audit",
    "Legal case studies law compliance contracts regulation liability",
]

_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
_X_train = _vectorizer.fit_transform(_TRAINING_TEXTS)
_clf = make_pipeline(StandardScaler(with_mean=False), SVC(kernel="linear"))
_clf.fit(_X_train, _LABELS)


def classify_text(text: str) -> str:
    """Classify a document's text into one of the predefined categories."""
    try:
        vec = _vectorizer.transform([text])
        return _clf.predict(vec)[0]
    except Exception as e:
        logger.warning(f"Classification failed: {e}")
        return "Unknown"


def extract_keywords_tfidf(text: str, num_keywords: int = 5) -> list[str]:
    """Extract the top-N TF-IDF keywords from document text."""
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        tfidf_matrix = vectorizer.fit_transform([text])
        feature_names = vectorizer.get_feature_names_out()
        scores = tfidf_matrix.toarray()[0]
        top_indices = np.argsort(scores)[-num_keywords:][::-1]
        return [feature_names[i] for i in top_indices if scores[i] > 0]
    except Exception as e:
        logger.warning(f"Keyword extraction failed: {e}")
        return []


# ── File text extraction ──────────────────────────────────────────────────────

def extract_text_from_pdf(file_path: str) -> str:
    text = ""
    try:
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                text += " " + page_text
    except Exception as e:
        logger.warning(f"Could not read PDF '{file_path}': {e}")
    return text.strip()


def extract_text_from_csv(file_path: str) -> str:
    try:
        df = pd.read_csv(file_path)
        # Use all string columns joined together for a richer representation
        return " ".join(df.select_dtypes(include="object").fillna("").values.flatten())
    except Exception as e:
        logger.warning(f"Could not read CSV '{file_path}': {e}")
        return ""


# ── Main entry point ──────────────────────────────────────────────────────────

def summarize_and_interpret(data_folder: str) -> list[dict]:
    """
    For each document in data_folder, extract keywords and classify it.
    Returns a list of dicts with keys: filename, keywords, classification.
    """
    results = []
    if not os.path.isdir(data_folder):
        return results

    for filename in os.listdir(data_folder):
        file_path = os.path.join(data_folder, filename)
        if filename.endswith(".pdf"):
            text = extract_text_from_pdf(file_path)
        elif filename.endswith(".csv"):
            text = extract_text_from_csv(file_path)
        else:
            continue

        keywords = extract_keywords_tfidf(text)
        classification = classify_text(text)

        results.append(
            {
                "filename": file_path.replace("\\", "/"),
                "keywords": keywords,
                "classification": classification,
            }
        )
        logger.info(f"Processed '{filename}': tag={classification}, keywords={keywords[:3]}")

    return results


data_folder = "data/"
documentInfo = summarize_and_interpret(data_folder)