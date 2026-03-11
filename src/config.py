from pathlib import Path

ROOT_DIR      = Path(__file__).resolve().parent.parent
DATA_DIR      = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR    = ROOT_DIR / "models"

RESUME_FOLDER         = DATA_DIR / "resumes"
EXTRACTED_TEXTS_PATH  = ARTIFACTS_DIR / "extracted_texts.pkl"
PROCESSED_CSV_PATH    = ARTIFACTS_DIR / "processed_resumes.csv"
PROCESSED_JOBLIB_PATH = ARTIFACTS_DIR / "processed_resumes.joblib"
FAISS_INDEX_PATH      = ARTIFACTS_DIR / "faiss_index.index"
METADATA_PATH         = ARTIFACTS_DIR / "resume_metadata.pkl"
EMBEDDINGS_PATH       = ARTIFACTS_DIR / "resume_embeddings.npy"
FASTTEXT_MODEL_PATH   = MODELS_DIR / "fasttext_model.bin"

SPACY_MODEL = "en_core_web_md"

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
