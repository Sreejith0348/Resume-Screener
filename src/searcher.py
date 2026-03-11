import logging
import numpy as np
import faiss
import pandas as pd
from dataclasses import dataclass
from gensim.models import FastText

from embedder import get_sentence_vector

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    rank: int
    filename: str
    similarity: float
    resume_text: str


def search_similar_resumes(
    job_description: str,
    fasttext_model: FastText,
    index: faiss.IndexFlatIP,
    metadata: pd.DataFrame,
    original_texts: dict[str, str] | None,
    top_k: int = 5,
) -> list[SearchResult]:
    if not job_description or not job_description.strip():
        raise ValueError("Job description must not be empty.")

    jd_vector = get_sentence_vector(fasttext_model, job_description.lower())
    jd_vector = jd_vector.reshape(1, -1).astype("float32")
    faiss.normalize_L2(jd_vector)

    distances, indices = index.search(jd_vector, top_k)

    results = []
    for rank, (idx, score) in enumerate(zip(indices[0], distances[0]), start=1):
        row = metadata.iloc[idx]
        filename = row["filename"]
        display_text = (
            original_texts.get(filename, row["processed_text"])
            if original_texts
            else row["processed_text"]
        )
        results.append(SearchResult(rank=rank, filename=filename, similarity=float(score), resume_text=display_text))

    return results
