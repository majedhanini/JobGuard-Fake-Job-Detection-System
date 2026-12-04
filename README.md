# 🛡️ JobGuard: Fake Job Posting Detection System

JobGuard is a machine learning system that reads a job posting and flags it if it looks like a scam, before a job seeker applies. Fake job ads are used to steal personal data and money, and JobGuard helps catch them from the posting's own text and details.

**🔗 Live app:** https://jobguard-fake-job-detection-system-lp6q5y69k5au3ltffhfhbf.streamlit.app/

---

## 📊 Dataset

| | |
|---|---|
| Source | [EMSCAD: Real or Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) (University of the Aegean, via Kaggle) |
| Postings | 17,880 |
| Real / Fake | 17,014 / 866 |
| Fake share | 4.9% (highly imbalanced) |
| Columns | 18: title, location, department, salary range, company profile, description, requirements, benefits, telecommuting, company logo, screening questions, employment type, experience, education, industry, function, and the `fraudulent` label |

## ⚙️ How it works

1. **Clean**: lowercase the text, remove HTML, links and symbols, and fill missing values.
2. **Features**:
   - TF-IDF on the combined text (top 10,000 words)
   - One-hot encoding for categories (employment type, experience, education, industry, function, country)
   - Binary flags (remote job, company logo, screening questions, missing company profile, and others)
   - Text length features
3. **Train**: 5 models on a stratified 70/30 train/test split, with 5-fold cross-validation and hyperparameter tuning. F1 on the fake class is the main metric, because accuracy is misleading when only 4.9% of postings are fake.
4. **Predict**: a new posting goes through the exact same steps, then the model decides.

## 🏆 Results

Test-set F1 score on the fake class:

| Model | Idea | Test F1 |
|---|---|---|
| **SVM (LinearSVC)** 🏆 | Best boundary between real and fake | **0.85** |
| XGBoost | Trees built one after another, each fixing errors | 0.83 |
| Naive Bayes | Word probabilities per class | 0.73 |
| Random Forest | Vote of many random trees | 0.71 |
| Decision Tree | Single tree of yes/no rules | 0.66 |

The best model is **SVM (LinearSVC)** with **F1 = 0.85** and **recall = 0.81** on fake postings. The full table (precision, recall, F1, accuracy) is in [`reports/model_comparison.csv`](reports/model_comparison.csv) and the charts are in [`reports/figures/`](reports/figures/).

**What the model learned (SVM):** words such as *link*, *aptitude staffing*, *financing* and *sales executive* push a posting towards FAKE, while words such as *commission*, *working hours*, *payroll* and *bank* push it towards REAL. See the Feature importance page in the app for the full list.

## 🖥️ The app

The Streamlit app (`app/app.py`) has five pages:

| Page | What it does |
|---|---|
| 🔍 **Check a job posting** | Paste a job ad (or load a random one from the dataset) and get a REAL / FAKE verdict |
| 🧪 **Test on a dataset** | Evaluate a model on 200 built-in samples or an uploaded CSV: metrics, confusion matrix and ROC curve |
| 📊 **Model comparison** | Cross-validation and test results of the 5 models side by side |
| ⭐ **Feature importance** | The words and details that push the model towards FAKE or REAL |
| ℹ️ **About** | Project summary, models and limitations |

You can switch between models from the sidebar.

## 📸 Screenshots

| Real posting | Fake posting |
|---|---|
| ![Real posting](reports/figures/screenshots/check_posting.png) | ![Fake posting](reports/figures/screenshots/check_fake.png) |

| Test on a dataset |
|---|
| ![Test on a dataset](reports/figures/screenshots/test_dataset.png) |

| Model comparison | Compare by metric |
|---|---|
| ![Model comparison](reports/figures/screenshots/model_comparison.png) | ![Compare by metric](reports/figures/screenshots/comparison_chart.png) |

| Feature importance | About |
|---|---|
| ![Feature importance](reports/figures/screenshots/feature_importance.png) | ![About](reports/figures/screenshots/about.png) |

## 📁 Project structure

```
JobGuard-Fake-Job-Detection-System/
├── app/
│   ├── app.py              # Streamlit entry point
│   ├── utils.py            # Shared preprocessing and helpers
│   ├── style.css           # App styling
│   └── views/              # The app pages
├── data/
│   ├── fake_job_postings.csv  # Original dataset
│   ├── samples.csv         # 200 sample postings for the app
│   ├── processed/          # Cleaned data
│   └── features/           # Feature matrices
├── models/                 # Saved trained models and vectorizer
├── notebooks/
│   ├── 01_eda.ipynb        # Exploratory data analysis
│   ├── 02_cleaning.ipynb   # Text cleaning and missing values
│   ├── 03_feature_engineering.ipynb # TF-IDF, one-hot, flags, text length
│   └── 04_modeling.ipynb   # Training, CV, tuning and evaluation
├── reports/
│   ├── figures/            # Charts (confusion matrices, comparisons, ...)
│   └── model_comparison.csv
├── requirements.txt
└── README.md
```

## 🚀 Run it locally

Requires **Python 3.12**. On Windows (PowerShell):

```powershell
git clone https://github.com/majedhanini/JobGuard-Fake-Job-Detection-System.git
cd JobGuard-Fake-Job-Detection-System

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
streamlit run app/app.py
```

On macOS / Linux, activate the venv with `source venv/bin/activate` instead.

The app opens at http://localhost:8501.

To retrain the models, run the notebooks in `notebooks/` in order (01 → 04).

## ⚠️ Limitations

- It analyzes the posting **text and details only**. It does not check links, emails or the platform.
- It was trained on **2012–2014 data** (EMSCAD), so newer scam styles may be missed.
- **English postings only.**
- It is a **helper tool, not a final verdict**. Always verify the company yourself.

## 🛠️ Built with

Python · pandas · scikit-learn · XGBoost · Streamlit

## 📚 Dataset credit

Vidros, S., Kolias, C., Kambourakis, G., & Akoglu, L. (2017). *Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset.* Future Internet, 9(1), 6. Dataset: EMSCAD, University of the Aegean, available on [Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction).

## 👥 Authors

- **Majed Hanini**
- **Rawnaq Marae**

Machine Learning (10672311), An-Najah National University, Fall 2026

📂 Repository: [JobGuard-Fake-Job-Detection-System](https://github.com/majedhanini/JobGuard-Fake-Job-Detection-System)
