import pandas as pd
import streamlit as st

from utils import REPORTS_DIR, apply_style, hero

apply_style()
hero("📊 Model comparison", "Official results of the 5 models on the 30% held-out test set.")

path = REPORTS_DIR / "model_comparison.csv"
if not path.exists():
    st.warning("reports/model_comparison.csv not found. Run 04_modeling.ipynb first.")
    st.stop()

comp = pd.read_csv(path, index_col="Model")
metrics = [c for c in comp.columns if pd.api.types.is_numeric_dtype(comp[c])]
best = comp["F1"].idxmax()

st.markdown(f"#### 🏆 Best model: **{best}**")
cols = st.columns(4)
for col, m in zip(cols, ["F1", "Recall", "Precision", "ROC-AUC"]):
    col.metric(m, f"{comp.loc[best, m]:.2f}")

st.markdown("#### 📋 All models")
st.dataframe(comp.style.highlight_max(axis=0, subset=metrics, color="#D7263D55").format("{:.3f}"),
             use_container_width=True)

st.markdown("#### 📈 Compare by metric")
chosen = st.pills("Metrics", metrics, selection_mode="multi",
                  default=["F1", "Recall", "Precision", "ROC-AUC"])
if chosen:
    st.bar_chart(comp[chosen], stack=False, height=380)

fig_path = REPORTS_DIR / "figures" / "model_comparison.png"
if fig_path.exists():
    with st.expander("Figure from the notebook"):
        st.image(str(fig_path), use_container_width=True)

with st.expander("📖 How to read these metrics"):
    st.markdown("""
- **Precision**: of the postings flagged as fake, how many were really fake.
- **Recall**: of all fake postings, how many the model caught. *Most important here*: missing a scam is costly.
- **F1**: balance between precision and recall. Used to pick the best model.
- **ROC-AUC**: how well the model ranks fake above real (1.0 = perfect).
- **Accuracy** is misleading here: only ~4.9% of postings are fake, so predicting "real" always gives ~95%.
- **CV F1 / CV Accuracy**: cross-validation scores with default settings, before tuning.
""")

st.info(f"**Why {best}?** Highest F1 and Recall on the test set: it catches the most scams "
        "while keeping false alarms low. Linear SVM also works very well on sparse TF-IDF text and trains in seconds.")