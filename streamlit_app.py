import sys
import joblib
import faiss
import pandas as pd
import streamlit as st
from pathlib import Path
from gensim.models import FastText

sys.path.insert(0, "src")

from config import (
    FASTTEXT_MODEL_PATH, FAISS_INDEX_PATH,
    METADATA_PATH, EXTRACTED_TEXTS_PATH,
)
from searcher import search_similar_resumes, SearchResult

st.set_page_config(page_title="Resume Screener", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #0f1117; }
    [data-testid="stSidebar"] { background: #161b27; border-right: 1px solid #2a2f3e; }
    .metric-card {
        background: #161b27; border: 1px solid #2a2f3e;
        border-radius: 10px; padding: 18px 22px;
        text-align: center; margin-bottom: 10px;
    }
    .metric-label { color: #8b92a5; font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 4px; }
    .metric-value { color: #e2e8f0; font-size: 26px; font-weight: 700; }
    .result-filename { color: #e2e8f0; font-size: 15px; font-weight: 600; }
    .score-high   { color: #4ade80; font-size: 20px; font-weight: 700; }
    .score-medium { color: #facc15; font-size: 20px; font-weight: 700; }
    .score-low    { color: #f87171; font-size: 20px; font-weight: 700; }
    .resume-preview {
        background: #0f1117; color: #cbd5e1; padding: 12px 16px;
        border-radius: 6px; font-family: monospace; font-size: 13px;
        white-space: pre-wrap; max-height: 360px; overflow-y: auto;
        border: 1px solid #2a2f3e;
    }
    .section-header {
        color: #e2e8f0; font-size: 16px; font-weight: 600;
        border-left: 3px solid #6366f1; padding-left: 10px;
        margin: 20px 0 12px 0;
    }
    div[data-testid="stTextArea"] textarea { background: #161b27; color: #e2e8f0; font-size: 14px; }
</style>
""", unsafe_allow_html=True)

SAMPLE_JDS = {
    "Select a sample...": "",
    "Data Scientist": "Looking for a data scientist with Python, TensorFlow, and NLP experience. Strong analytical skills and machine learning algorithms expertise required.",
    "Java Developer": "Develop and maintain Java-based applications with clean, efficient code. Experience with Spring, databases, and version control essential.",
    "Full Stack Developer": "Seeking full stack developer proficient in React, Node.js, and MongoDB. REST APIs, Docker, and AWS/Azure experience required.",
    "DevOps Engineer": "DevOps engineer needed with CI/CD pipelines, Kubernetes, Docker, and cloud infrastructure. Python or Bash scripting required.",
    "Business Analyst": "Business analyst with strong requirements gathering, stakeholder management, and Agile/Scrum experience. SQL and data visualization a plus.",
}


@st.cache_resource(show_spinner=False)
def load_all_artifacts():
    missing = [str(p) for p in [FASTTEXT_MODEL_PATH, FAISS_INDEX_PATH, METADATA_PATH] if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"Missing artifacts: {missing}. Run `python pipeline.py` first.")
    ft_model       = FastText.load(str(FASTTEXT_MODEL_PATH))
    index          = faiss.read_index(str(FAISS_INDEX_PATH))
    metadata       = joblib.load(str(METADATA_PATH))
    original_texts = joblib.load(str(EXTRACTED_TEXTS_PATH)) if Path(EXTRACTED_TEXTS_PATH).exists() else None
    return ft_model, index, metadata, original_texts


def score_class(s: float) -> str:
    return "score-high" if s >= 0.85 else ("score-medium" if s >= 0.70 else "score-low")


def metric_card(col, label: str, value: str):
    col.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_result(r: SearchResult):
    pct = r.similarity * 100
    c1, c2 = st.columns([5, 1])
    c1.markdown(f'<div class="result-filename">{r.rank}. {r.filename}</div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="{score_class(r.similarity)}">{pct:.1f}%</div>', unsafe_allow_html=True)
    with st.expander("View resume"):
        preview = r.resume_text[:2500] + ("\n\n[... truncated ...]" if len(r.resume_text) > 2500 else "")
        st.markdown(f'<div class="resume-preview">{preview}</div>', unsafe_allow_html=True)
        st.caption(f"Showing {min(len(r.resume_text), 2500):,} of {len(r.resume_text):,} characters")
    st.markdown("<hr style='border-color:#2a2f3e;margin:6px 0'>", unsafe_allow_html=True)


def main():
    st.markdown(
        "<h1 style='color:#e2e8f0;font-size:24px;font-weight:700;margin-bottom:4px;'>AI Resume Screening System</h1>"
        "<p style='color:#8b92a5;font-size:13px;margin-bottom:20px;'>FastText embeddings + FAISS cosine similarity</p>",
        unsafe_allow_html=True,
    )

    try:
        with st.spinner("Loading models..."):
            ft_model, index, metadata, original_texts = load_all_artifacts()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    if original_texts is None:
        st.warning("Original resume texts not found. Showing processed text. Re-run pipeline.py to fix.")

    with st.sidebar:
        st.markdown("## Configuration\n---")
        top_k = st.slider("Results to return", 1, 20, 5)
        st.markdown("---\n### Dataset")
        metric_card(st, "Resumes indexed", str(index.ntotal))
        st.markdown("<br>", unsafe_allow_html=True)
        metric_card(st, "Embedding dim", str(ft_model.vector_size))
        st.markdown("---\n### Tips\n- Be specific with required skills\n- Mention years of experience\n- Include key technologies")

    col_input, col_stats = st.columns([3, 1])

    with col_input:
        st.markdown('<div class="section-header">Job Description</div>', unsafe_allow_html=True)
        sample = st.selectbox("Load a sample", list(SAMPLE_JDS.keys()), label_visibility="collapsed")
        job_description = st.text_area(
            "Enter job description",
            value=SAMPLE_JDS[sample],
            height=220,
            placeholder="Paste a job description here...",
            label_visibility="collapsed",
        )
        search_clicked = st.button("Find Matching Resumes", type="primary", use_container_width=True)

    with col_stats:
        st.markdown('<div class="section-header">Query Info</div>', unsafe_allow_html=True)
        metric_card(st, "Word count", str(len(job_description.split()) if job_description else 0))
        st.markdown("<br>", unsafe_allow_html=True)
        metric_card(st, "Returning top", str(top_k))

    if search_clicked:
        if len(job_description.strip()) < 20:
            st.warning("Please enter a more detailed job description (at least 20 characters).")
            return

        with st.spinner(f"Searching {index.ntotal:,} resumes..."):
            try:
                results = search_similar_resumes(
                    job_description, ft_model, index, metadata, original_texts, top_k=top_k
                )
            except Exception as e:
                st.error(f"Search failed: {e}")
                return

        st.markdown(f'<div class="section-header">Top {top_k} Matching Resumes</div>', unsafe_allow_html=True)
        for r in results:
            render_result(r)

        csv = pd.DataFrame([{
            "Rank": r.rank,
            "Filename": r.filename,
            "Similarity (%)": f"{r.similarity * 100:.2f}"
        } for r in results])
        st.download_button("Download Results (CSV)", csv.to_csv(index=False), "results.csv", "text/csv", use_container_width=True)


if __name__ == "__main__":
    main()
