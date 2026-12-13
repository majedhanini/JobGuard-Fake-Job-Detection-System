"""Home page: check one job posting.

The user fills the form (or loads a random sample), the posting goes through the
same preprocessing + features as training, and the selected model predicts
REAL / FAKE. All 5 models are also shown with a majority vote."""

import pandas as pd
import streamlit as st

from utils import (ROOT, MODEL_FILES, preprocess, make_features, get_transformers,
                   get_model, predict_one, apply_style, hero)

# Page style + header
apply_style()
hero("🔍 Check a job posting",
     "Paste a job ad from LinkedIn, Telegram or any job site to see if it looks suspicious.")

# Fitted transformers + model chosen in the sidebar (SVM by default)
tfidf, ohe, scaler = get_transformers()
model_name = st.session_state.get("model_name", "SVM")

# Form fields entered as free text (also used as session_state keys)
TEXTS = ["title", "company_profile", "description", "requirements", "benefits",
         "industry", "function", "location"]
# Checkbox key -> dataset column
CHECKS = {"telecommuting": "telecommuting", "has_logo": "has_company_logo",
          "has_questions": "has_questions"}
# Dropdown choices (values from the dataset)
OPTIONS = {
    "employment_type": ["Unknown", "Full-time", "Part-time", "Contract", "Temporary", "Other"],
    "required_experience": ["Unknown", "Internship", "Entry level", "Associate",
                            "Mid-Senior level", "Director", "Executive", "Not Applicable"],
    "required_education": ["Unknown", "High School or equivalent", "Bachelor's Degree",
                           "Master's Degree", "Doctorate", "Associate Degree",
                           "Certification", "Unspecified"],
}


@st.cache_data
def load_samples():
    """200 example postings (100 fake + 100 real) for the Random button."""
    return pd.read_csv(ROOT / "data" / "samples.csv")


def random_posting():
    """Fill the form with a random sample and remember its true label."""
    row = load_samples().sample(1).iloc[0]
    for k in TEXTS:
        st.session_state[k] = "" if pd.isna(row.get(k)) else str(row[k])
    for k in OPTIONS:
        st.session_state[k] = "Unknown" if pd.isna(row.get(k)) else str(row[k])
    for k, col in CHECKS.items():
        st.session_state[k] = bool(row.get(col, 0))
    st.session_state["truth"] = int(row["fraudulent"])


def clear():
    """Reset all form fields and forget the true label."""
    for k in TEXTS:
        st.session_state[k] = ""
    for k in OPTIONS:
        st.session_state[k] = "Unknown"
    for k in CHECKS:
        st.session_state[k] = False
    st.session_state.pop("truth", None)


def options_for(key):
    """Keep the list, but add the value from the dataset if it's not in it."""
    opts, val = OPTIONS[key], st.session_state.get(key, "Unknown")
    return opts if val in opts else opts + [val]


# ---- Buttons ----
b1, b2, _ = st.columns([1, 1, 4])
b1.button("🎲 Random posting", on_click=random_posting, use_container_width=True,
          help="Loads a real posting from the dataset (100 fake + 100 real samples)")
b2.button("🧹 Clear", on_click=clear, use_container_width=True)

if "truth" in st.session_state:
    st.caption("📂 Loaded a real posting from the dataset. Analyze it, then compare with the actual label.")

# ---- Input form (left: text, right: details) ----
with st.form("job_form"):
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("##### 📝 Posting text")
        title = st.text_input("Job title *", key="title")
        description = st.text_area("Job description *", height=170, key="description")
        company_profile = st.text_area("Company profile", height=90, key="company_profile")
        requirements = st.text_area("Requirements", height=90, key="requirements")
        benefits = st.text_area("Benefits", height=70, key="benefits")
    with right:
        st.markdown("##### 📋 Job details")
        employment_type = st.selectbox("Employment type", options_for("employment_type"), key="employment_type")
        required_experience = st.selectbox("Experience", options_for("required_experience"), key="required_experience")
        required_education = st.selectbox("Education", options_for("required_education"), key="required_education")
        industry = st.text_input("Industry", placeholder="e.g. Information Technology and Services", key="industry")
        function = st.text_input("Function", placeholder="e.g. Engineering", key="function")
        location = st.text_input("Location", placeholder="US, NY, New York", key="location")
        telecommuting = st.checkbox("Remote job", key="telecommuting")
        has_logo = st.checkbox("Company has a logo", key="has_logo")
        has_questions = st.checkbox("Has screening questions", key="has_questions")

    submitted = st.form_submit_button("🛡️ Analyze posting", type="primary", use_container_width=True)

# ---- Prediction ----
if submitted:
    # Need at least some text to analyze
    if not title.strip() and not description.strip():
        st.warning("Please enter at least a job title or description.")
        st.stop()

    # One-row DataFrame in the raw dataset format -> clean -> features
    raw = pd.DataFrame([{
        "title": title, "company_profile": company_profile, "description": description,
        "requirements": requirements, "benefits": benefits,
        "employment_type": employment_type, "required_experience": required_experience,
        "required_education": required_education, "industry": industry,
        "function": function, "location": location,
        "telecommuting": int(telecommuting), "has_company_logo": int(has_logo),
        "has_questions": int(has_questions)}])
    X = make_features(preprocess(raw), tfidf, ohe, scaler)

    # Prediction of the selected model
    pred, score = predict_one(get_model(model_name), X)
    st.divider()
    r1, r2 = st.columns([2, 1], gap="large")
    with r1:   # verdict box
        if pred:
            st.markdown(f"<div class='result-fake'><h3>⚠️ Suspicious posting</h3>"
                        f"<p><b>{model_name}</b> flags this posting as likely <b>FAKE</b>. "
                        f"Be careful before sharing personal or bank details.</p></div>",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='result-real'><h3>✅ Looks legitimate</h3>"
                        f"<p><b>{model_name}</b> predicts this posting is <b>REAL</b>.</p></div>",
                        unsafe_allow_html=True)
    with r2:   # fraud score
        st.metric("Fraud score", f"{score:.0%}")
        st.progress(score)

    # If a random sample was loaded, compare with its real label
    truth = st.session_state.get("truth")
    if truth is not None:
        label = "FAKE" if truth else "REAL"
        if truth == pred:
            st.success(f"🎯 Actual label: **{label}**. {model_name} got it right!")
        else:
            st.error(f"❌ Actual label: **{label}**. {model_name} got this one wrong.")

    # ---- All 5 models + majority vote ----
    st.markdown("#### 🤖 What do all 5 models say?")
    rows, votes = [], 0
    for name in MODEL_FILES:
        p, s = predict_one(get_model(name), X)
        votes += p
        row = {"Model": name, "Prediction": "FAKE ⚠️" if p else "REAL ✅", "Fraud score": s}
        if truth is not None:
            row["Correct"] = "✅" if p == truth else "❌"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True,
                 column_config={"Fraud score": st.column_config.ProgressColumn(
                     "Fraud score", format="percent", min_value=0, max_value=1)})
    verdict = "FAKE ⚠️" if votes >= 3 else "REAL ✅"
    st.markdown(f"**Majority vote:** {votes} of 5 models say FAKE → **{verdict}**")

    st.caption("ℹ️ Helper tool, not a final verdict. It analyzes the posting text only (not links or "
               "the platform) and was trained on 2012–2014 data. SVM scores are approximations. "
               "Random samples may include postings the models saw during training.")
