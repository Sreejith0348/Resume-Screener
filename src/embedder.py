import logging
import joblib
import numpy as np
import faiss
import pandas as pd
from pathlib import Path
from gensim.models import FastText
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

FASTTEXT_CONFIG = {
    "vector_size": 300,
    "window": 5,
    "min_count": 1,
    "sg": 1,
    "min_n": 2,
    "max_n": 5,
    "epochs": 10,
    "workers": 4,
}


def tokenize_corpus(texts: list[str]) -> list[list[str]]:
    logger.info(f"Tokenizing {len(texts)} documents...")
    return [text.split() for text in texts]


def train_fasttext(sentences: list[list[str]]) -> FastText:
    logger.info("Training FastText model...")
    model = FastText(**FASTTEXT_CONFIG)
    model.build_vocab(sentences)
    model.train(sentences, total_examples=len(sentences), epochs=FASTTEXT_CONFIG["epochs"])
    logger.info(f"FastText trained — vocab: {len(model.wv)}, dim: {model.vector_size}")
    return model


def save_fasttext(model: FastText, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    logger.info(f"FastText model saved to '{path}'")


def load_fasttext(path: str) -> FastText:
    if not Path(path).exists():
        raise FileNotFoundError(f"FastText model not found at '{path}'. Run pipeline.py first.")
    model = FastText.load(path)
    logger.info(f"FastText model loaded from '{path}'")
    return model


def get_sentence_vector(model: FastText, text: str) -> np.ndarray:
    words = text.lower().split()
    word_vecs = [model.wv[w] for w in words if w in model.wv]
    if not word_vecs:
        return np.zeros(model.vector_size, dtype="float32")
    return np.mean(word_vecs, axis=0).astype("float32")


def generate_embeddings(model: FastText, texts: list[str]) -> np.ndarray:
    logger.info(f"Generating embeddings for {len(texts)} resumes...")
    vectors = [get_sentence_vector(model, text) for text in tqdm(texts, desc="Embedding")]
    embeddings = np.array(vectors, dtype="float32")
    faiss.normalize_L2(embeddings)
    logger.info(f"Embeddings shape: {embeddings.shape}")
    return embeddings


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    logger.info(f"FAISS index built — {index.ntotal} vectors, dim={dim}")
    return index


def save_faiss_index(index: faiss.IndexFlatIP, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, path)
    logger.info(f"FAISS index saved to '{path}'")


def load_faiss_index(path: str) -> faiss.IndexFlatIP:
    if not Path(path).exists():
        raise FileNotFoundError(f"FAISS index not found at '{path}'. Run pipeline.py first.")
    index = faiss.read_index(path)
    logger.info(f"FAISS index loaded — {index.ntotal} entries")
    return index


def save_metadata(metadata: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(metadata, path, compress=3)
    logger.info(f"Metadata saved to '{path}'")


def load_metadata(path: str) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"Metadata not found at '{path}'.")
    return joblib.load(path)


if __name__ == "__main__":
    from config import (
        PROCESSED_CSV_PATH, FASTTEXT_MODEL_PATH,
        FAISS_INDEX_PATH, METADATA_PATH, EMBEDDINGS_PATH,
    )
    df = pd.read_csv(str(PROCESSED_CSV_PATH))
    texts = df["processed_text"].tolist()
    metadata = df[["filename", "processed_text"]]

    sentences = tokenize_corpus(texts)
    ft_model = train_fasttext(sentences)
    save_fasttext(ft_model, str(FASTTEXT_MODEL_PATH))

    embeddings = generate_embeddings(ft_model, texts)
    np.save(str(EMBEDDINGS_PATH), embeddings)

    index = build_faiss_index(embeddings)
    save_faiss_index(index, str(FAISS_INDEX_PATH))
    save_metadata(metadata, str(METADATA_PATH))
