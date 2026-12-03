import streamlit as st

from utils import MODEL_FILES, get_transformers, get_model

st.set_page_config(page_title="JobGuard", page_icon="🛡️", layout="wide")

# Load everything once (cached), so switching pages is instant
get_transformers()
for name in MODEL_FILES:
    get_model(name)

pages = {
    "Detection": [
        st.Page("views/home.py", title="Check a job posting", icon="🔍", default=True),
        st.Page("views/test_data.py", title="Test on a dataset", icon="🧪"),
    ],
    "Analysis": [
        st.Page("views/comparison.py", title="Model comparison", icon="📊"),
        st.Page("views/importance.py", title="Feature importance", icon="⭐"),
    ],
    "Info": [
        st.Page("views/about.py", title="About", icon="ℹ️"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    st.title("🛡️ JobGuard")
    st.caption("Fake Job Detection System")
    st.selectbox("Model", list(MODEL_FILES), index=0, key="model_name")
    st.divider()
    st.caption("Best model: **SVM** · F1 0.85 · Recall 0.81")

nav.run()