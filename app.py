from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd
import streamlit as st

from evaluator import evaluate_model
from generate_dataset import build_dataset
from model import train_model
from parser import extract_text_from_pdf
from preprocess import preprocess_text
from similarity import (
    compute_bert_similarity,
    compute_job_resume_similarity,
    compute_resume_to_resume_similarity,
)
from skills import analyze_skill_match, skill_sets_to_strings
from utils import (
    MODEL_DIR,
    ROOT_DIR,
    ScoreBreakdown,
    compute_final_score,
    dataframe_to_csv_download,
    log_event,
    safe_load_joblib,
    setup_logging,
)

MODEL_PATH = MODEL_DIR / "model.pkl"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"
DATA_DIR = ROOT_DIR / "data"
DATASET_PATH = DATA_DIR / "dataset.csv"


def ensure_model_exists() -> None:
    """Auto-generate dataset and train model if artifacts are missing."""
    if MODEL_PATH.exists() and VECTORIZER_PATH.exists():
        return

    DATA_DIR.mkdir(exist_ok=True)
    if not DATASET_PATH.exists():
        with st.spinner("Generating training dataset..."):
            df = build_dataset(n_per_class=200)
            df.to_csv(DATASET_PATH, index=False)

    with st.spinner("Training model (first run only — takes ~10 seconds)..."):
        train_model(data_path=DATASET_PATH)


def load_model_and_vectorizer():
    clf = safe_load_joblib(MODEL_PATH)
    vec = safe_load_joblib(VECTORIZER_PATH)
    return clf, vec


def summarize_resume(text: str, max_chars: int = 300) -> str:
    if not text:
        return "No text could be extracted from this resume."
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def explain_candidate(
    name: str,
    skills_found: List[str],
    missing_skills: List[str],
    tfidf_score_pct: float,
    bert_score_pct: float,
    final_score_pct: float,
) -> str:
    reasons: List[str] = []
    if tfidf_score_pct >= 70:
        reasons.append("high textual similarity to the job description")
    elif tfidf_score_pct >= 40:
        reasons.append("moderate similarity to the job description")
    else:
        reasons.append("low similarity to the job description")

    if bert_score_pct >= 70:
        reasons.append("strong semantic alignment captured by BERT")
    elif bert_score_pct >= 40:
        reasons.append("moderate semantic alignment captured by BERT")
    else:
        reasons.append("limited semantic alignment captured by BERT")

    if missing_skills:
        gap_phrase = f"lacks some important skills such as {', '.join(missing_skills[:3])}"
    else:
        gap_phrase = "covers almost all of the requested skills"

    return (
        f"{name} was scored based on {', '.join(reasons)}, and {gap_phrase}. "
        f"Final score: {final_score_pct:.1f}."
    )


def main() -> None:
    setup_logging()
    st.set_page_config(
        page_title="AI Resume Screening System",
        layout="wide",
    )

    st.title("AI Resume Screening System")
    st.write(
        "Upload multiple resumes and provide a job description. "
        "The system ranks candidates using TF-IDF similarity, BERT semantic similarity, "
        "skill matching, and a supervised machine learning model (Logistic Regression)."
    )

    # Auto-train on first run — no manual setup needed
    ensure_model_exists()

    with st.sidebar:
        st.header("Job Configuration")
        job_role = st.selectbox(
            "Job Role (optional preset)",
            ["Custom", "Data Scientist", "AI/ML Engineer", "Data Analyst"],
            index=0,
        )

        if job_role == "Data Scientist":
            default_jd = (
                "Looking for a data scientist with strong Python, machine learning, and SQL "
                "experience. Experience with scikit-learn and data visualization is a plus."
            )
        elif job_role == "AI/ML Engineer":
            default_jd = (
                "AI/ML engineer with deep learning experience using TensorFlow or PyTorch, "
                "strong Python, and experience deploying models to production."
            )
        elif job_role == "Data Analyst":
            default_jd = (
                "Data analyst with strong SQL, Excel, dashboarding (Tableau/Power BI), "
                "and basic statistics knowledge."
            )
        else:
            default_jd = ""

        job_description = st.text_area(
            "Job Description",
            value=default_jd,
            height=200,
            help="Paste the full job description here.",
        )

        st.markdown("---")
        st.subheader("Model Evaluation")
        if st.button("Run evaluation on training dataset"):
            try:
                metrics = evaluate_model(data_path=DATASET_PATH)
                st.success(
                    f"Accuracy: {metrics['accuracy']:.3f}, "
                    f"Precision: {metrics['precision']:.3f}, "
                    f"Recall: {metrics['recall']:.3f}, "
                    f"F1: {metrics['f1']:.3f}"
                )
            except Exception as e:
                st.error(f"Could not evaluate model: {e}")

    uploaded_files = st.file_uploader(
        "Upload Resume PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    analyze_clicked = st.button("Analyze Candidates")

    if not analyze_clicked:
        return

    if not job_description.strip():
        st.error("Please provide a job description before analyzing.")
        return

    if not uploaded_files:
        st.error("Please upload at least one resume PDF.")
        return

    log_event("analysis_started", {"num_resumes": len(uploaded_files)})

    with st.spinner("Processing resumes..."):
        clf, vectorizer = load_model_and_vectorizer()

        resume_names: List[str] = []
        resume_texts: List[str] = []
        summaries: List[str] = []

        for uploaded in uploaded_files:
            if not uploaded.name.lower().endswith(".pdf"):
                st.warning(f"Skipping non-PDF file: {uploaded.name}")
                continue

            text = extract_text_from_pdf(uploaded)
            if not text:
                st.warning(f"No extractable text found in {uploaded.name}.")
                continue

            resume_names.append(uploaded.name)
            resume_texts.append(text)
            summaries.append(summarize_resume(text))

        if not resume_texts:
            st.error("No usable resumes after parsing. Please check your files.")
            return

        sim_scores_raw = compute_job_resume_similarity(job_description, resume_texts)
        tfidf_scores_pct = [s * 100 for s in sim_scores_raw]

        bert_scores_raw, bert_error = compute_bert_similarity(job_description, resume_texts)
        if bert_error:
            st.warning(
                "BERT model could not be loaded; falling back to TF-IDF for semantic scoring. "
                f"Details: {bert_error}"
            )
            bert_scores_raw = sim_scores_raw.copy()
        bert_scores_pct = [s * 100 for s in bert_scores_raw]

        skill_analyses = [
            analyze_skill_match(resume_texts[i], job_description)
            for i in range(len(resume_texts))
        ]

        model_probs: List[float | None] = [None] * len(resume_texts)
        if clf is not None and vectorizer is not None:
            combined_texts = [
                preprocess_text(resume_texts[i]) + " " + preprocess_text(job_description)
                for i in range(len(resume_texts))
            ]
            X_vec = vectorizer.transform(combined_texts)
            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X_vec)[:, 1]
                model_probs = [float(p) for p in probs]

        score_breakdowns: List[ScoreBreakdown] = []
        combined_final_scores_pct: List[float] = []
        for i in range(len(resume_texts)):
            breakdown = compute_final_score(
                similarity_score=sim_scores_raw[i],
                skills_score=skill_analyses[i].match_score,
                model_probability=model_probs[i],
            )
            score_breakdowns.append(breakdown)
            combined_score = 0.5 * sim_scores_raw[i] + 0.5 * bert_scores_raw[i]
            combined_final_scores_pct.append(round(combined_score * 100, 2))

        duplicate_pairs = compute_resume_to_resume_similarity(resume_texts)
        duplicates = [(i, j, s) for (i, j, s) in duplicate_pairs if s >= 0.9]

    rows = []
    for idx, name in enumerate(resume_names):
        skills_str = ", ".join(skill_sets_to_strings(skill_analyses[idx].detected_skills))
        missing_str = ", ".join(skill_sets_to_strings(skill_analyses[idx].missing_skills))
        breakdown = score_breakdowns[idx]
        explanation = explain_candidate(
            name=name,
            skills_found=skill_sets_to_strings(skill_analyses[idx].detected_skills),
            missing_skills=skill_sets_to_strings(skill_analyses[idx].missing_skills),
            tfidf_score_pct=tfidf_scores_pct[idx],
            bert_score_pct=bert_scores_pct[idx],
            final_score_pct=combined_final_scores_pct[idx],
        )
        rows.append(
            {
                "Candidate": name,
                "TF-IDF Score %": round(tfidf_scores_pct[idx], 2),
                "BERT Score %": round(bert_scores_pct[idx], 2),
                "Combined Final Score %": combined_final_scores_pct[idx],
                "Skills Match %": breakdown.skills_score,
                "Model Probability": breakdown.model_probability,
                "Final Score %": breakdown.final_score,
                "Skills Found": skills_str,
                "Missing Skills": missing_str,
                "Summary": summaries[idx],
                "Explanation": explanation,
            }
        )

    results_df = pd.DataFrame(rows)
    results_df.sort_values(by="Combined Final Score %", ascending=False, inplace=True)
    results_df.reset_index(drop=True, inplace=True)

    top_candidate = results_df.iloc[0]

    st.success("Analysis complete.")

    st.subheader("Top Candidate")
    st.markdown(
        f"**{top_candidate['Candidate']}** — Final Combined Score: "
        f"**{top_candidate['Combined Final Score %']:.2f}%**"
    )
    st.write(top_candidate["Explanation"])

    st.subheader("How Scoring Works")
    st.info(
        "BERT captures semantic meaning beyond keywords. "
        "Final combined score = 0.5 × TF-IDF score + 0.5 × BERT score."
    )

    st.subheader("Ranking Table")
    st.dataframe(
        results_df[
            [
                "Candidate",
                "TF-IDF Score %",
                "BERT Score %",
                "Combined Final Score %",
                "Skills Match %",
                "Model Probability",
            ]
        ],
        use_container_width=True,
    )

    st.subheader("Score Distribution")
    st.bar_chart(
        data=results_df.set_index("Candidate")[["Combined Final Score %"]],
        use_container_width=True,
    )

    st.subheader("Detailed Candidate Breakdown")
    for _, row in results_df.iterrows():
        with st.expander(f"{row['Candidate']} — {row['Combined Final Score %']:.2f}%"):
            st.markdown("**Resume Summary**")
            st.write(row["Summary"])

            st.markdown("**Skills Found**")
            st.write(row["Skills Found"] or "None detected.")

            st.markdown("**Missing Skills (Gap Analysis)**")
            st.write(row["Missing Skills"] or "No obvious gaps relative to the job description.")

            st.markdown("**Score Breakdown**")
            st.write(
                f"TF-IDF Score: {row['TF-IDF Score %']:.2f}%  \n"
                f"BERT Score: {row['BERT Score %']:.2f}%  \n"
                f"Combined Final Score: {row['Combined Final Score %']:.2f}%  \n"
                f"Skills Match: {row['Skills Match %']:.2f}%  \n"
                f"Model Probability: {row['Model Probability'] if row['Model Probability'] is not None else 'N/A'}  \n"
                f"Final Score: {row['Final Score %']:.2f}%"
            )

            st.markdown("**Explanation**")
            st.write(row["Explanation"])

    if duplicates:
        st.subheader("Potential Duplicate Resumes")
        dup_rows: List[Tuple[str, str, float]] = []
        for i, j, s in duplicates:
            dup_rows.append((resume_names[i], resume_names[j], s))
        dup_df = pd.DataFrame(dup_rows, columns=["Resume A", "Resume B", "Similarity"])
        st.dataframe(dup_df, use_container_width=True)
    else:
        st.info("No highly similar (duplicate) resumes detected.")

    st.subheader("Download Results")
    csv_bytes = dataframe_to_csv_download(results_df)
    st.download_button(
        label="Download results as CSV",
        data=csv_bytes,
        file_name="resume_screening_results.csv",
        mime="text/csv",
    )

    log_event(
        "analysis_finished",
        {
            "num_candidates": int(results_df.shape[0]),
            "top_candidate": str(top_candidate["Candidate"]),
        },
    )


if __name__ == "__main__":
    main()