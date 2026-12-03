import pandas as pd
import streamlit as st

from utils import (feature_names, importance, get_transformers, get_model,
                   apply_style, hero)

apply_style()
hero("⭐ Feature importance", "Which words and details push the model towards FAKE or REAL.")

tfidf, ohe, scaler = get_transformers()
model_name = st.session_state.get("model_name", "SVM")
model = get_model(model_name)

top_n = st.slider("Number of features", 10, 30, 15)
imp = importance(model, feature_names(tfidf, ohe))


def to_df(s):
    return pd.DataFrame({"Feature": s.index, "Weight": s.values})


if model_name in ["SVM", "Naive Bayes"]:
    st.caption(f"**{model_name}** gives each feature a direction: positive → FAKE, negative → REAL.")
    fake = imp.sort_values(ascending=False).head(top_n)
    real = imp.sort_values().head(top_n).abs()

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### 🚩 Top signs of a FAKE posting")
        st.bar_chart(to_df(fake), x="Feature", y="Weight", horizontal=True,
                     color="#DC2626", height=top_n * 28 + 60, sort="-Weight")
    with c2:
        st.markdown("#### ✅ Top signs of a REAL posting")
        st.bar_chart(to_df(real), x="Feature", y="Weight", horizontal=True,
                     color="#3B82F6", height=top_n * 28 + 60, sort="-Weight")
else:
    st.caption(f"**{model_name}** shows how much each feature is used by the trees (no direction).")
    top = imp.sort_values(ascending=False).head(top_n)
    st.bar_chart(to_df(top), x="Feature", y="Weight", horizontal=True,
                 color="#3B82F6", height=top_n * 28 + 60, sort="-Weight")

with st.expander("💡 What does this tell us?"):
    st.markdown("""
- **Fake postings** often mention money, links and "apply" urgently, and lack company details.
- **Real postings** describe the job clearly: specific skills, tools, working hours and benefits.
- Features like `no_company_profile` and `has_company_logo` show that **missing company info** is a strong warning sign.
- Some words (company names, `nbsp`) reflect patterns in this dataset, not general rules.
""")