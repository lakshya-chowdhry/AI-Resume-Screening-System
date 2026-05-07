"""
generate_dataset.py
-------------------
Generates a synthetic resume-job-description dataset and saves it to
data/dataset.csv so that model.py can train without a real dataset.

Run once before training:
    python generate_dataset.py
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

SEED = 42
random.seed(SEED)

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_PATH = DATA_DIR / "dataset.csv"

# ── building blocks ──────────────────────────────────────────────────────────

POSITIVE_RESUME_BLOCKS = [
    "Experienced data scientist with 4 years of experience in Python, machine learning, and SQL. "
    "Built classification and regression models using scikit-learn and TensorFlow. "
    "Strong background in data pipeline design, ETL, and cloud deployment on AWS.",

    "Machine learning engineer skilled in PyTorch, deep learning, and natural language processing. "
    "Deployed production models using Docker and Kubernetes on GCP. "
    "Proficient in Python, Scala, and distributed computing with Spark.",

    "Data analyst with expertise in SQL, Tableau, Power BI, and Excel. "
    "Strong statistics background and experience building dashboards for business stakeholders. "
    "Comfortable with Python and basic machine learning workflows.",

    "AI engineer with hands-on experience in computer vision and NLP using TensorFlow and Keras. "
    "Developed end-to-end pipelines integrating AWS SageMaker. "
    "Strong Python and Linux skills, familiar with CI/CD practices.",

    "Software engineer with data science skills: regression, clustering, pandas, numpy, matplotlib. "
    "Contributed to open-source scikit-learn projects. "
    "Excellent communication and teamwork abilities.",

    "Senior data scientist with 6 years of experience. Expert in Python, R, SQL, and machine learning. "
    "Led cross-functional teams and delivered predictive models that reduced churn by 18%. "
    "Proficient in AWS, Airflow, and Hadoop.",

    "ML researcher with publications in NLP and time series forecasting. "
    "Skilled in PyTorch, transformers, and large language models. "
    "Experience with data warehouse design and Spark.",

    "Data engineer with strong ETL, Airflow, and Hadoop skills. "
    "Built scalable data pipelines on Azure. "
    "Solid Python and SQL background, familiar with machine learning workflows.",

    "Business intelligence developer with Tableau, Power BI, SQL, and Excel expertise. "
    "Delivered dashboards to C-suite. Strong critical thinking and presentation skills.",

    "Full-stack data scientist: data engineering, machine learning, and visualization. "
    "Python, SQL, scikit-learn, TensorFlow, Docker, Kubernetes, and git proficiency. "
    "Leadership and problem solving in agile teams.",
]

NEGATIVE_RESUME_BLOCKS = [
    "Graphic designer with 5 years of experience in Adobe Photoshop, Illustrator, and InDesign. "
    "Managed social media campaigns and produced marketing collateral for consumer brands.",

    "HR specialist experienced in talent acquisition, onboarding, and employee relations. "
    "Administered payroll and benefits programs for organizations of 200+ staff.",

    "Civil engineer specializing in structural design and AutoCAD drafting. "
    "Managed road construction projects and coordinated with government agencies.",

    "Accountant with expertise in bookkeeping, tax filing, and financial reporting. "
    "Proficient in QuickBooks and Microsoft Excel for financial modeling.",

    "Marketing coordinator with experience in SEO, content writing, and email marketing. "
    "Managed Google Ads campaigns and tracked KPIs using Google Analytics.",

    "Customer service representative with strong interpersonal skills. "
    "Resolved escalated complaints and trained junior staff in CRM tools.",

    "Physical education teacher with 8 years of classroom and coaching experience. "
    "Developed fitness curricula and organized inter-school sports events.",

    "Nurse with clinical experience in ICU and emergency medicine. "
    "Skilled in patient assessment, medication administration, and electronic health records.",

    "Legal assistant with experience in contract review, filing, and client communication. "
    "Familiar with legal research tools and case management software.",

    "Supply chain coordinator with expertise in inventory management, logistics, and vendor relations. "
    "Experienced with SAP ERP system and international shipping regulations.",
]

JOB_DESCRIPTIONS = [
    "We are looking for a Data Scientist with strong Python and SQL skills. "
    "Experience with machine learning frameworks such as scikit-learn or TensorFlow is required. "
    "Knowledge of cloud platforms (AWS, GCP) is a plus.",

    "AI/ML Engineer needed with deep learning experience in PyTorch or TensorFlow. "
    "Must have Python expertise and experience deploying models to production using Docker/Kubernetes.",

    "Data Analyst role requiring SQL, Excel, and Tableau or Power BI skills. "
    "Strong statistics knowledge and ability to communicate insights to non-technical stakeholders.",

    "Seeking a machine learning practitioner with NLP experience. "
    "Familiarity with transformer models and large-scale data pipelines using Spark or Airflow preferred.",

    "Data Engineer position: design and maintain ETL pipelines, data warehouses, and cloud infrastructure. "
    "SQL, Python, Hadoop or Spark, and Airflow experience required.",
]


def generate_row(resume_text: str, job_description: str, label: int) -> dict:
    return {
        "Resume_Text": resume_text,
        "Job_Description": job_description,
        "Label": label,
    }


def build_dataset(n_per_class: int = 200) -> pd.DataFrame:
    rows = []

    for _ in range(n_per_class):
        resume = random.choice(POSITIVE_RESUME_BLOCKS)
        jd = random.choice(JOB_DESCRIPTIONS)
        # Add minor variation
        filler = random.choice([
            " Passionate about innovation and continuous learning.",
            " Seeking a challenging role in a data-driven organization.",
            " Open to relocation and remote work.",
            "",
        ])
        rows.append(generate_row(resume + filler, jd, label=1))

    for _ in range(n_per_class):
        resume = random.choice(NEGATIVE_RESUME_BLOCKS)
        jd = random.choice(JOB_DESCRIPTIONS)
        filler = random.choice([
            " Looking for new opportunities.",
            " Dedicated professional with strong work ethic.",
            "",
        ])
        rows.append(generate_row(resume + filler, jd, label=0))

    df = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = build_dataset(n_per_class=200)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Dataset saved to {OUTPUT_PATH}  ({len(df)} rows)")