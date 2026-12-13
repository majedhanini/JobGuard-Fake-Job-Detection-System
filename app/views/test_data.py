"""Test on a dataset page: evaluate the selected model on many postings
(built-in samples or an uploaded CSV) and download the predictions."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)

from utils import (ROOT, preprocess, make_features, get_transformers, get_model,
                   fraud_score, apply_style, hero)

# Page style + header
apply_style()
hero("🧪 Test on a dataset", "Evaluate a model on many postings at once and download the predictions.")

# Fitted transformers + model chosen in the sidebar
tfidf, ohe, scaler = get_transformers()
model_name = st.session_state.get("model_name", "SVM")
model = get_model(model_name)

# ---- Choose the data ----
src = st.radio("Data source", ["📂 Built-in samples (200 postings)", "⬆️ Upload a CSV"],
               horizontal=True)
if src.startswith("📂"):
    data = pd.read_csv(ROOT / "data" / "samples.csv")
else:
    file = st.file_uploader("Upload a CSV in the same format as fake_job_postings.csv", type="csv")
    if file is None:
        st.info("The file needs the posting columns and a `fraudulent` column (0 = real, 1 = fake).")
        st.stop()
    data = pd.read_csv(file)

# ---- Quick overview of the data ----
c1, c2, c3 = st.columns(3)
c1.metric("Postings", f"{len(data):,}")
if "fraudulent" in data.columns:
    c2.metric("Fake", int(data["fraudulent"].sum()))
    c3.metric("Real", int((data["fraudulent"] == 0).sum()))
with st.expander("Preview data"):
    st.dataframe(data.head(20), use_container_width=True)

# True labels are required to compute the metrics
if "fraudulent" not in data.columns:
    st.error("The file needs a `fraudulent` column (0 = real, 1 = fake).")
    st.stop()

# ---- Evaluate ----
if st.button(f"🚀 Evaluate {model_name}", type="primary", use_container_width=True):
    with st.spinner("Cleaning and predicting..."):
        # Same preprocessing + features as training, then predict
        y = data["fraudulent"].astype(int).values
        X = make_features(preprocess(data), tfidf, ohe, scaler)
        y_pred = model.predict(X)
        y_score = fraud_score(model, X)

    st.subheader(f"Results: {model_name}")
    # Metrics
    m = st.columns(5)
    m[0].metric("Accuracy", f"{accuracy_score(y, y_pred):.3f}")
    m[1].metric("Precision", f"{precision_score(y, y_pred, zero_division=0):.3f}")
    m[2].metric("Recall", f"{recall_score(y, y_pred):.3f}")
    m[3].metric("F1", f"{f1_score(y, y_pred):.3f}")
    m[4].metric("ROC-AUC", f"{roc_auc_score(y, y_score):.3f}")

    # Confusion matrix (left) and ROC curve (right)
    g1, g2 = st.columns(2)
    with g1:
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(y, y_pred, display_labels=["Real", "Fake"],
                                                ax=ax, cmap="Reds", colorbar=False)
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)
    with g2:
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_predictions(y, y_score, ax=ax, name=model_name)
        ax.lines[0].set_color("#D7263D")
        ax.plot([0, 1], [0, 1], "k--")
        ax.set_title("ROC Curve")
        st.pyplot(fig)

    # Predictions table + download
    out = data[["title", "fraudulent"]].copy()
    out["prediction"] = y_pred
    out["fraud_score"] = y_score.round(3)
    out["correct"] = (out["prediction"] == out["fraudulent"]).map({True: "✅", False: "❌"})
    st.markdown("##### Predictions")
    st.dataframe(out, use_container_width=True, height=300)
    st.download_button("⬇️ Download predictions", out.to_csv(index=False),
                       "predictions.csv", "text/csv")

st.caption("Note: the built-in samples and the original dataset include postings used for training, "
           "so scores may look higher than the real test results in the Model comparison page.")
