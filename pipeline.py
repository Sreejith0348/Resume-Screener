import argparse
import logging
import sys
import numpy as np
import joblib
import pandas as pd

sys.path.insert(0, "src")

from config import (
    RESUME_FOLDER, EXTRACTED_TEXTS_PATH,
    PROCESSED_CSV_PATH, PROCESSED_JOBLIB_PATH,
    FASTTEXT_MODEL_PATH, FAISS_INDEX_PATH,
    METADATA_PATH, EMBEDDINGS_PATH,
)
from extractor import extract_all_resumes, save_extracted_texts
from preprocessor import load_spacy_model, preprocess_all, save_processed
from embedder import (
    tokenize_corpus, train_fasttext, save_fasttext,
    generate_embeddings, build_faiss_index, save_faiss_index,
    save_metadata,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_pipeline(skip_extract: bool = False, skip_preprocess: bool = False):
    if skip_extract:
        logger.info("Skipping extraction — loading existing extracted texts...")
        resume_texts = joblib.load(str(EXTRACTED_TEXTS_PATH))
    else:
        logger.info("=== Step 1/3: Extracting resumes ===")
        resume_texts = extract_all_resumes(str(RESUME_FOLDER))
        save_extracted_texts(resume_texts, str(EXTRACTED_TEXTS_PATH))

    if skip_preprocess:
        logger.info("Skipping preprocessing — loading processed CSV...")
        df = pd.read_csv(str(PROCESSED_CSV_PATH))
    else:
        logger.info("=== Step 2/3: Preprocessing resumes ===")
        nlp = load_spacy_model()
        df = preprocess_all(resume_texts, nlp)
        save_processed(df, str(PROCESSED_CSV_PATH), str(PROCESSED_JOBLIB_PATH))

    logger.info("=== Step 3/3: Training FastText + building FAISS index ===")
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

    logger.info("Pipeline complete. Run: streamlit run streamlit_app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resume screening pipeline")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--skip-preprocess", action="store_true")
    args = parser.parse_args()
    run_pipeline(skip_extract=args.skip_extract, skip_preprocess=args.skip_preprocess)
