# 💰 Loan Default Risk Predictor

An end-to-end machine learning project that predicts whether a loan applicant is likely to default, built with a full workflow from EDA to a deployed, interactive web app.

🔗 **Live App:** [loan-default-app-wavpsepajtzw6nagbgefvw.streamlit.app](https://loan-default-app-wavpsepajtzw6nagbgefvw.streamlit.app)

📓 **Notebook:** [loan_default_model.ipynb](./loan_default_model.ipynb)

---

## 📌 Overview

Given an applicant's financial and demographic details (income, credit score, employment history, DTI ratio, etc.), the model estimates the **probability of loan default** — helping simulate a real-world credit risk screening tool.

The project covers the full ML lifecycle: data exploration, imbalanced classification, model comparison, hyperparameter tuning, explainability, business cost analysis, and deployment as a live web app.

## 📊 Dataset

- **Source:** [Loan Default Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/nikhil1e9/loan-default)
- **Size:** 255,347 rows × 18 columns
- **Target:** `Default` (binary, imbalanced — ~88.4% repaid / ~11.6% default)
- **Features:** Age, Income, Loan Amount, Credit Score, Months Employed, Number of Credit Lines, Interest Rate, Loan Term, DTI Ratio, Education, Employment Type, Marital Status, Loan Purpose, and mortgage/dependent/co-signer flags

## 🔍 Workflow

| Step | What was done |
|---|---|
| EDA | Class distribution, correlation heatmap, credit score vs. default, default rate by loan purpose, DTI vs. interest rate |
| Preprocessing | Null/duplicate checks, binary flag mapping, one-hot encoding of categoricals |
| Feature Engineering | `loan_to_income_ratio`, `credit_lines_per_year_employed` |
| Imbalance Handling | SMOTE oversampling (train set only, after the train-test split) |
| Modeling | Logistic Regression (baseline), Random Forest, XGBoost, LightGBM |
| Validation | Stratified K-Fold cross-validation |
| Tuning | RandomizedSearchCV on LightGBM |
| Threshold Optimization | Precision-recall tradeoff analysis to find the best F1 threshold |
| Explainability | SHAP summary and force plots |
| Business Analysis | Cost-based comparison of default vs. tuned decision threshold |
| Deployment | Model + scaler saved with `joblib`, served via a Streamlit app |

## 🏆 Results

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.241 | 0.605 | 0.345 | 0.746 |
| XGBoost | 0.197 | 0.754 | 0.313 | 0.746 |
| **LightGBM (tuned)** | **0.307** | **0.439** | **0.361** | **0.749** |

- Best hyperparameters found via `RandomizedSearchCV`: `n_estimators=300, max_depth=6, learning_rate=0.1, num_leaves=31, subsample=1.0, colsample_bytree=1.0`
- Optimal decision threshold (max F1): **0.383** (vs. default 0.5)

### 💵 Business Impact
Using illustrative costs (missed default = $5,000, wrongly flagged good applicant = $500):

| Threshold | Estimated Cost |
|---|---|
| Default (0.5) | $23,271,500 |
| Tuned (0.383) | $19,572,500 |
| **Savings** | **$3,699,000** |

This shows that threshold tuning — not just model choice — has a direct, measurable impact on business outcomes.

## 🧠 Explainability

SHAP was used to interpret individual predictions, showing which features (e.g. Credit Score, Interest Rate, DTI Ratio) push an applicant's risk up or down — important for transparency in lending decisions.

## 🚀 Try It Yourself

The live app lets you enter applicant details and get an instant default probability:
👉 [**Open the app**](https://loan-default-app-wavpsepajtzw6nagbgefvw.streamlit.app)

### Run locally
```bash
git clone https://github.com/abhiidubey4/loan-default-app.git
cd loan-default-app
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 🛠️ Tech Stack

- **Language:** Python
- **ML:** scikit-learn, XGBoost, LightGBM, imbalanced-learn (SMOTE)
- **Explainability:** SHAP
- **Deployment:** Streamlit Community Cloud
- **Core libraries:** pandas, numpy, matplotlib, seaborn, joblib

## 📁 Repository Structure

```
├── loan_default_model.ipynb       # Full notebook: EDA → modeling → explainability
├── streamlit_app.py               # Web app for interactive predictions
├── loan_default_model.pkl         # Trained LightGBM model
├── loan_default_scaler.pkl        # StandardScaler for numeric features
├── loan_default_features.pkl      # Expected feature order
├── loan_default_threshold.pkl     # Optimized decision threshold
└── requirements.txt                # Python dependencies
```

## ⚠️ Notes & Limitations

- Cross-validation and hyperparameter search were run on stratified samples of the training data to keep runtime reasonable; the notebook includes comments on how to scale this up with more compute.
- Business cost figures are illustrative — real deployment would need actual cost data from a lending institution.
- This is a portfolio/learning project and is not intended for real lending decisions.

---

⭐ If you found this useful, consider starring the repo!
