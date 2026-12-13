"""Model comparison page: reads reports/model_comparison.csv and best_params.csv
(both created by 04_modeling.ipynb) and shows tables and charts."""

import pandas as pd
import streamlit as st

from utils import REPORTS_DIR, apply_style, hero

# Page style + header
apply_style()
hero("📊 Model comparison",
     "5-fold cross-validation (mean ± std) and test results of the 5 models side by side")

# Stop early if the notebook has not produced the results yet
path = REPORTS_DIR / "model_comparison.csv"
if not path.exists():
    st.warning("reports/model_comparison.csv not found. Run 04_modeling.ipynb first.")
    st.stop()

# Load results; split mean columns from "... std" columns
comp = pd.read_csv(path, index_col="Model")
std_cols = [c for c in comp.columns if c.endswith(" std")]
metrics = [c for c in comp.select_dtypes("number").columns if c not in std_cols]
best = comp["F1"].idxmax()   # best model = highest test F1

# ---- Best model cards ----
st.markdown(f"#### 🏆 Best model: **{best}**")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Test F1", f"{comp.loc[best, 'F1']:.3f}")
c2.metric("Recall", f"{comp.loc[best, 'Recall']:.3f}")
c3.metric("Precision", f"{comp.loc[best, 'Precision']:.3f}")
c4.metric("ROC-AUC", f"{comp.loc[best, 'ROC-AUC']:.3f}")

# ---- CV (mean ± std) vs test ----
st.markdown("#### 🔁 Cross-validation vs test")
st.caption("CV = 5-fold stratified cross-validation on the 70% training set, "
           "using the tuned models. Test = the 30% held-out test set.")
# Build "mean ± std" text columns (falls back to mean only if std is missing)
cv_vs_test = pd.DataFrame(index=comp.index)
for m in ["CV Accuracy", "CV F1"]:
    if f"{m} std" in comp.columns:
        cv_vs_test[f"{m} (mean ± std)"] = [
            f"{a:.3f} ± {s:.3f}" for a, s in zip(comp[m], comp[f"{m} std"])]
    else:
        cv_vs_test[m] = comp[m].map("{:.3f}".format)
cv_vs_test["Test Accuracy"] = comp["Test Accuracy"].map("{:.3f}".format)
cv_vs_test["Test F1"] = comp["F1"].map("{:.3f}".format)
st.dataframe(cv_vs_test, width="stretch")

# ---- Full table ----
st.markdown("#### 📋 All metrics")
# Highlight the best value in each column
st.dataframe(comp[metrics].style.highlight_max(color="#D7263D55").format("{:.3f}"),
             width="stretch")

# ---- Best hyperparameters ----
params_path = REPORTS_DIR / "best_params.csv"
if params_path.exists():
    st.markdown("#### ⚙️ Best hyperparameters")
    st.caption("Chosen by GridSearchCV / RandomizedSearchCV (5-fold CV, scoring = F1).")
    params = pd.read_csv(params_path, index_col="Model")
    st.dataframe(params, width="stretch")

# ---- Chart ----
st.markdown("#### 📈 Compare by metric")
# User picks which metrics to plot
chosen = st.pills("Metrics", metrics, selection_mode="multi",
                  default=[m for m in ["F1", "Recall", "Precision", "ROC-AUC"] if m in metrics])
if chosen:
    st.bar_chart(comp[chosen], stack=False, height=380)

# Same chart as saved by the notebook
fig_path = REPORTS_DIR / "figures" / "model_comparison.png"
if fig_path.exists():
    with st.expander("Figure from the notebook"):
        st.image(str(fig_path), width="stretch")

# ---- Explanation of the metrics ----
with st.expander("📖 How to read these metrics"):
    st.markdown("""
- **Precision**: of the postings flagged as fake, how many were really fake.
- **Recall**: of all fake postings, how many the model caught. *Most important here*: missing a scam is costly.
- **F1**: balance between precision and recall. Used to pick the best model.
- **ROC-AUC**: how well the model ranks fake above real (1.0 = perfect).
- **Accuracy** is misleading here: only ~4.9% of postings are fake, so predicting "real" always gives ~95%.
- **CV F1 / CV Accuracy**: mean ± standard deviation over 5 cross-validation folds of the training set, using the tuned models. A small std means the model is stable across different data splits.
""")

# Why the best model was chosen
st.info(f"**Why {best}?** Highest F1 and Recall on the test set: it catches the most scams "
        "while keeping false alarms low. Linear SVM also works very well on sparse TF-IDF text and trains in seconds.")
