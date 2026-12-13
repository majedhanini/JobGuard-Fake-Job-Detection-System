"""Shared helpers for the JobGuard Streamlit app.

The preprocessing and feature steps here must match the notebooks exactly:
    - preprocess()    -> 02_cleaning.ipynb
    - make_features() -> 03_feature_engineering.ipynb
so the saved models receive inputs in the same format they were trained on.
"""

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import hstack, csr_matrix


# ============================================================
# Paths
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


# ============================================================
# Column groups (same as in the notebooks)
# ============================================================
# Text columns: cleaned and combined into one "text" column
TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]

# Categorical columns whose missing values are filled with "Unknown"
CAT_FILL_COLS = ["employment_type", "required_experience", "required_education",
                 "industry", "function", "department", "location"]

# Categorical columns that are one-hot encoded
CAT_FEATURES = ["employment_type", "required_experience", "required_education",
                "function", "industry", "country"]

# Numeric features
BINARY_FEATURES = ["telecommuting", "has_company_logo", "has_questions",
                   "no_company_profile", "no_requirements", "no_benefits"]
LENGTH_FEATURES = ["text_len", "word_count"]

# Display name -> saved model file (first one is the default in the sidebar)
MODEL_FILES = {
    "SVM": "svm.joblib",
    "XGBoost": "xgboost.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Random Forest": "random_forest.joblib",
    "Decision Tree": "decision_tree.joblib",
}


# ============================================================
# Preprocessing (same steps as 02_cleaning.ipynb)
# ============================================================
def clean_text(text):
    """Same cleaning as 02_cleaning.ipynb (step 6)."""
    text = str(text).lower()
    text = re.sub(r"#\w+_[a-z0-9]+#", " ", text)   # anonymized tokens
    text = re.sub(r"<.*?>", " ", text)               # html tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)    # urls
    text = re.sub(r"[^a-z\s]", " ", text)            # letters only
    text = re.sub(r"\s+", " ", text).strip()         # extra spaces
    return text


def preprocess(df_raw):
    """Raw postings -> same columns as clean_jobs.csv (steps 3, 4, 6, 7, 8 of 02)."""
    df = df_raw.copy()

    # Make sure every expected column exists (user input may not have all of them)
    for col in TEXT_COLS + CAT_FILL_COLS:
        if col not in df.columns:
            df[col] = np.nan
    # Binary columns: default 0, and force them to integers
    for col in ["telecommuting", "has_company_logo", "has_questions"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # 3) Missing values (+ company profile flag); blank strings count as missing
    df[TEXT_COLS] = df[TEXT_COLS].replace(r"^\s*$", np.nan, regex=True)
    df["no_company_profile"] = df["company_profile"].isnull().astype(int)
    df[TEXT_COLS] = df[TEXT_COLS].fillna("")
    df[CAT_FILL_COLS] = (df[CAT_FILL_COLS].replace(r"^\s*$", np.nan, regex=True)
                         .fillna("Unknown"))

    # 4) Split location into country / state / city
    loc = df["location"].astype(str).str.split(",", n=2, expand=True).reindex(columns=[0, 1, 2])
    for i, col in enumerate(["country", "state", "city"]):
        df[col] = loc[i].fillna("").astype(str).str.strip().replace("", "Unknown")

    # 6) Clean text
    for col in TEXT_COLS:
        df[col] = df[col].apply(clean_text)

    # 7) Combine all text fields into one column
    df["text"] = (df["title"] + " " + df["company_profile"] + " " + df["description"] + " " +
                  df["requirements"] + " " + df["benefits"]).str.replace(r"\s+", " ", regex=True).str.strip()

    # 8) Simple text features
    df["text_len"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()
    df["no_requirements"] = (df["requirements"] == "").astype(int)
    df["no_benefits"] = (df["benefits"] == "").astype(int)
    return df


# ============================================================
# Features (same order as 03_feature_engineering.ipynb)
# ============================================================
def make_features(df, tfidf, ohe, scaler):
    """Same order as 03: TF-IDF + one-hot + binary + scaled lengths."""
    X_text = tfidf.transform(df["text"])
    X_cat = ohe.transform(df[CAT_FEATURES])
    X_len = scaler.transform(np.log1p(df[LENGTH_FEATURES]))
    X_num = np.hstack([df[BINARY_FEATURES].values, X_len]).astype(float)
    return hstack([X_text, X_cat, csr_matrix(X_num)]).tocsr()


def feature_names(tfidf, ohe):
    """Name of every column in the feature matrix, in the same order."""
    return np.concatenate([tfidf.get_feature_names_out(),
                           ohe.get_feature_names_out(CAT_FEATURES),
                           BINARY_FEATURES + LENGTH_FEATURES])


# ============================================================
# Loading saved transformers and models
# ============================================================
def load_transformers():
    """Load the fitted (tfidf, ohe, scaler) from models/."""
    return (joblib.load(MODELS_DIR / "tfidf.joblib"),
            joblib.load(MODELS_DIR / "ohe.joblib"),
            joblib.load(MODELS_DIR / "scaler.joblib"))


def load_model(name):
    """Load one trained model by its display name (key of MODEL_FILES)."""
    return joblib.load(MODELS_DIR / MODEL_FILES[name])


# Cached versions: loaded once and shared by all pages
@st.cache_resource(show_spinner="Loading transformers...")
def get_transformers():
    """Cached load_transformers()."""
    return load_transformers()


@st.cache_resource(show_spinner="Loading model...")
def get_model(name):
    """Cached load_model()."""
    return load_model(name)


# ============================================================
# Prediction and model insight
# ============================================================
def fraud_score(model, X):
    """Probability of fake (0-1). SVM has no probabilities, so we squash its score."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-model.decision_function(X)))   # sigmoid


def predict_one(model, X):
    """Returns (prediction 0/1, fraud score 0-1) for one posting."""
    return int(model.predict(X)[0]), float(fraud_score(model, X)[0])


def importance(model, names):
    """Importance of each feature for the given model.

    - SVM / Naive Bayes: signed values, positive = pushes towards Fake
    - Tree models: feature_importances_ (always positive, no direction)
    """
    if hasattr(model, "coef_"):
        values = np.ravel(model.coef_)
    elif hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:  # Naive Bayes
        values = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    return pd.Series(values, index=names)


# ============================================================
# UI helpers
# ============================================================
def apply_style():
    """Inject the custom CSS from style.css into the page."""
    st.html(Path(__file__).parent / "style.css")


def hero(title, subtitle):
    """Page header banner (styled by the .hero class in style.css)."""
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p></div>",
                unsafe_allow_html=True)