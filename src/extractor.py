import os
import logging
import joblib
import docx2txt
from pathlib import Path
from PyPDF2 import PdfReader
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".docx", ".pdf"}


def extract_docx(file_path: str) -> str:
    text = docx2txt.process(file_path)
    return text.strip() if text else ""


def extract_pdf(file_path: str) -> str:
    text_parts = []
    with open(file_path, "rb") as f:
        reader = PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts).strip()


def extract_resume(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext == ".docx":
        return extract_docx(file_path)
    elif ext == ".pdf":
        return extract_pdf(file_path)
    raise ValueError(f"Unsupported file type: {ext}")


def extract_all_resumes(folder_path: str) -> dict[str, str]:
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Resume folder not found: {folder_path}")

    files = [f for f in folder.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS]
    if not files:
        raise ValueError(f"No supported resume files found in: {folder_path}")

    logger.info(f"Found {len(files)} resume files")

    resume_texts = {}
    for file_path in tqdm(files, desc="Extracting resumes"):
        try:
            text = extract_resume(str(file_path))
            if text:
                resume_texts[file_path.name] = text
            else:
                logger.warning(f"Empty extraction: {file_path.name}")
        except Exception as e:
            logger.error(f"Failed to extract '{file_path.name}': {e}")

    logger.info(f"Extracted {len(resume_texts)} resumes successfully")
    return resume_texts


def save_extracted_texts(resume_texts: dict, output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(resume_texts, output_path, compress=3)
    logger.info(f"Saved extracted texts to '{output_path}'")


if __name__ == "__main__":
    from config import RESUME_FOLDER, EXTRACTED_TEXTS_PATH
    texts = extract_all_resumes(str(RESUME_FOLDER))
    save_extracted_texts(texts, str(EXTRACTED_TEXTS_PATH))
