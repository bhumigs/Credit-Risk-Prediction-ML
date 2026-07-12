import streamlit as st
import pandas as pd
import joblib
import numpy as np

model = joblib.load("models/credit_risk_xgb_model.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

st.title("Credit Risk Prediction")

st.write("Predict probability of loan default using Machine Learning")

income = st.number_input("Annual Income", min_value=0)
credit = st.number_input("Credit Amount", min_value=0)
annuity = st.number_input("Loan Annuity", min_value=0)
age = st.number_input("Age", min_value=18, max_value=100)
employment = st.number_input("Employment Years", min_value=0)

if st.button("Predict Risk"):

    data = pd.DataFrame(
        np.zeros((1, len(feature_columns))),
        columns=feature_columns
    )

    if "AMT_INCOME_TOTAL" in data.columns:
        data["AMT_INCOME_TOTAL"] = income

    if "AMT_CREDIT" in data.columns:
        data["AMT_CREDIT"] = credit

    if "AMT_ANNUITY" in data.columns:
        data["AMT_ANNUITY"] = annuity

    if "AGE" in data.columns:
        data["AGE"] = age

    if "EMPLOYMENT_YEARS" in data.columns:
        data["EMPLOYMENT_YEARS"] = employment

    probability = model.predict_proba(data)[0][1]

    st.success(
        f"Default Risk Probability: {probability:.2%}"
    )
