"""
Loan Default Prediction — Streamlit Demo App
---------------------------------------------
Run locally with:
    streamlit run streamlit_app.py

Requires the following files (produced by loan_default_model.ipynb) to be
in the same folder:
    loan_default_model.pkl
    loan_default_scaler.pkl
    loan_default_features.pkl
    loan_default_threshold.pkl
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Default Predictor", page_icon="💰", layout="centered")

# ---------------- Load artifacts ----------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("loan_default_model.pkl")
    scaler = joblib.load("loan_default_scaler.pkl")
    feature_names = joblib.load("loan_default_features.pkl")
    threshold = joblib.load("loan_default_threshold.pkl")
    return model, scaler, feature_names, threshold

model, scaler, feature_names, threshold = load_artifacts()

numeric_cols = ['Age', 'Income', 'LoanAmount', 'CreditScore', 'MonthsEmployed',
                 'NumCreditLines', 'InterestRate', 'LoanTerm', 'DTIRatio']
scale_cols = numeric_cols + ['loan_to_income_ratio', 'credit_lines_per_year_employed']

st.title("💰 Loan Default Risk Predictor")
st.write("Enter applicant details to estimate the probability of loan default.")

# ---------------- Input form ----------------
with st.form("applicant_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 18, 100, 35)
        income = st.number_input("Annual Income ($)", 0, 1_000_000, 60000, step=1000)
        loan_amount = st.number_input("Loan Amount ($)", 0, 1_000_000, 15000, step=500)
        credit_score = st.number_input("Credit Score", 300, 850, 650)
        months_employed = st.number_input("Months Employed", 0, 600, 36)
        num_credit_lines = st.number_input("Number of Credit Lines", 0, 30, 3)

    with col2:
        interest_rate = st.number_input("Interest Rate (%)", 0.0, 40.0, 12.0, step=0.1)
        loan_term = st.selectbox("Loan Term (months)", [12, 24, 36, 48, 60])
        dti_ratio = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.3, step=0.01)
        education = st.selectbox("Education", ["High School", "Bachelor's", "Master's", "PhD"])
        employment_type = st.selectbox("Employment Type", ["Full-time", "Part-time", "Self-employed", "Unemployed"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])

    col3, col4 = st.columns(2)
    with col3:
        loan_purpose = st.selectbox("Loan Purpose", ["Auto", "Business", "Education", "Home", "Other"])
        has_mortgage = st.radio("Has Mortgage?", ["Yes", "No"], horizontal=True)
    with col4:
        has_dependents = st.radio("Has Dependents?", ["Yes", "No"], horizontal=True)
        has_cosigner = st.radio("Has Co-Signer?", ["Yes", "No"], horizontal=True)

    submitted = st.form_submit_button("Predict Default Risk")

# ---------------- Prediction ----------------
if submitted:
    raw = {
        'Age': age, 'Income': income, 'LoanAmount': loan_amount, 'CreditScore': credit_score,
        'MonthsEmployed': months_employed, 'NumCreditLines': num_credit_lines,
        'InterestRate': interest_rate, 'LoanTerm': loan_term, 'DTIRatio': dti_ratio,
        'HasMortgage': 1 if has_mortgage == "Yes" else 0,
        'HasDependents': 1 if has_dependents == "Yes" else 0,
        'HasCoSigner': 1 if has_cosigner == "Yes" else 0,
    }

    # derived features (must match notebook feature engineering)
    raw['loan_to_income_ratio'] = loan_amount / (income + 1)
    raw['credit_lines_per_year_employed'] = num_credit_lines / ((months_employed / 12) + 0.1)

    # one-hot columns — initialise all to 0, then set the selected category to 1
    row = pd.DataFrame([raw])
    for col in feature_names:
        if col not in row.columns:
            row[col] = 0

    cat_map = {
        'Education': education, 'EmploymentType': employment_type,
        'MaritalStatus': marital_status, 'LoanPurpose': loan_purpose,
    }
    for prefix, value in cat_map.items():
        dummy_col = f"{prefix}_{value}"
        if dummy_col in row.columns:
            row[dummy_col] = 1

    row = row[feature_names]  # ensure correct column order
    row[scale_cols] = scaler.transform(row[scale_cols])

    proba = model.predict_proba(row)[:, 1][0]
    prediction = "⚠️ Likely to Default" if proba >= threshold else "✅ Likely to Repay"

    st.subheader("Prediction Result")
    st.metric("Default Probability", f"{proba:.1%}")
    st.write(f"**Decision (threshold = {threshold:.2f}):** {prediction}")
    st.progress(min(float(proba), 1.0))
