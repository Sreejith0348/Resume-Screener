import re
import logging
import joblib
import pandas as pd
import spacy
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

KEEP_POS = {"NOUN", "VERB", "ADJ", "NUM"}


def load_spacy_model(model_name: str = "en_core_web_md") -> spacy.Language:
    try:
        nlp = spacy.load(model_name, disable=["ner", "parser"])
        logger.info(f"Loaded spaCy model: {model_name}")
        return nlp
    except OSError:
        raise OSError(
            f"spaCy model '{model_name}' not found. "
            f"Run: python -m spacy download {model_name}"
        )


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def lemmatize_text(text: str, nlp: spacy.Language) -> str:
    doc = nlp(text)
    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop
        and token.pos_ in KEEP_POS
        and (token.is_alpha or token.like_num)
    ]
    return " ".join(tokens)


def preprocess_resume(text: str, nlp: spacy.Language) -> str:
    return lemmatize_text(clean_text(text), nlp)


def preprocess_all(resume_texts: dict[str, str], nlp: spacy.Language) -> pd.DataFrame:
    df = pd.DataFrame(list(resume_texts.items()), columns=["filename", "text"])
    logger.info(f"Preprocessing {len(df)} resumes...")

    processed = []
    for raw_text in tqdm(df["text"], desc="Cleaning & lemmatizing"):
        processed.append(preprocess_resume(raw_text, nlp))

    df["processed_text"] = processed

    empty = (df["processed_text"].str.strip() == "").sum()
    if empty:
        logger.warning(f"{empty} resumes produced empty output after preprocessing")

    logger.info("Preprocessing complete")
    return df


def save_processed(df: pd.DataFrame, csv_path: str, joblib_path: str) -> None:
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df[["filename", "processed_text"]].to_csv(csv_path, index=False)
    logger.info(f"Saved CSV to '{csv_path}'")
    joblib.dump(df, joblib_path, compress=3)
    logger.info(f"Saved joblib to '{joblib_path}'")


if __name__ == "__main__":
    from config import EXTRACTED_TEXTS_PATH, PROCESSED_CSV_PATH, PROCESSED_JOBLIB_PATH
    raw_data = joblib.load(str(EXTRACTED_TEXTS_PATH))
    nlp = load_spacy_model()
    df = preprocess_all(raw_data, nlp)
    save_processed(df, str(PROCESSED_CSV_PATH), str(PROCESSED_JOBLIB_PATH))
