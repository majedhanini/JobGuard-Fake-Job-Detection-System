"""About page: project summary, pipeline steps, model results and limitations."""

import streamlit as st

from utils import apply_style, hero

# Page style + header
apply_style()
hero("ℹ️ About JobGuard", "A machine learning system that detects fake job postings from their content.")

# Key numbers
c1, c2, c3, c4 = st.columns(4)
c1.metric("Postings", "17,880")
c2.metric("Fake share", "4.9%")
c3.metric("Models", "5")
c4.metric("Best F1 (SVM)", "0.85")

# ---- Problem ----
st.markdown("### 🎯 The problem")
st.write("Fake job ads are used to steal personal data and money from job seekers. "
         "JobGuard reads a posting and flags it if it looks like a scam, before the user applies.")

# ---- Pipeline (same steps as the notebooks) ----
st.markdown("### ⚙️ How it works")
s1, s2, s3, s4 = st.columns(4)
with s1:
    st.markdown("**1. Clean**")
    st.caption("Lowercase, remove HTML, links and symbols; fill missing values.")
with s2:
    st.markdown("**2. Features**")
    st.caption("TF-IDF on text (10k words), one-hot categories, binary flags, text length.")
with s3:
    st.markdown("**3. Train**")
    st.caption("5 models, stratified 70/30 split, 5-fold CV and hyperparameter tuning.")
with s4:
    st.markdown("**4. Predict**")
    st.caption("New postings go through the exact same steps, then the model decides.")

# ---- Models (test F1 from 04_modeling) ----
st.markdown("### 🤖 Models")
st.markdown("""
| Model | Idea | Test F1 |
|---|---|---|
| **SVM (LinearSVC)** 🏆 | Best boundary between real and fake | **0.85** |
| XGBoost | Trees built one after another, each fixing errors | 0.83 |
| Naive Bayes | Word probabilities per class | 0.73 |
| Random Forest | Vote of many random trees | 0.71 |
| Decision Tree | Single tree of yes/no rules | 0.66 |
""")

# ---- Limitations ----
st.markdown("### ⚠️ Limitations")
st.markdown("""
- Analyzes the posting **text and details only**; it does not check links, emails or the platform.
- Trained on **2012–2014** data (EMSCAD), so newer scam styles may be missed.
- English postings only.
- A **helper tool**, not a final verdict: always verify the company yourself.
""")

# ---- Tools and dataset ----
st.markdown("### 🛠️ Built with")
st.markdown("`Python` · `pandas` · `scikit-learn` · `XGBoost` · `Streamlit`")
st.caption("Dataset: EMSCAD Fake Job Postings (University of the Aegean), via Kaggle.")
