# resume-screener

Semantic resume screening system using FastText embeddings and FAISS similarity search to rank candidates against a job description. Includes a Streamlit dashboard for interactive search.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

## Usage

**1. Add resumes**
Place `.docx` or `.pdf` files in `data/resumes/`.

**2. Run the pipeline**
```bash
python pipeline.py
```

**3. Launch the dashboard**
```bash
streamlit run streamlit_app.py
```

## Pipeline flags

```bash
python pipeline.py --skip-extract      # skip extraction, use existing pkl
python pipeline.py --skip-preprocess   # skip preprocessing, use existing csv
```

## Project structure

```
resume_screener/
├── data/resumes/        # input resumes (.docx, .pdf)
├── artifacts/           # generated: index, metadata, embeddings
├── models/              # generated: fasttext model
├── src/
│   ├── config.py
│   ├── extractor.py
│   ├── preprocessor.py
│   ├── embedder.py
│   └── searcher.py
├── pipeline.py
├── streamlit_app.py
└── requirements.txt
```
