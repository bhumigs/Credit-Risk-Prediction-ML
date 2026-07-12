# Credit Risk Prediction using Machine Learning

## Overview
A machine learning project that predicts the probability of loan default by analyzing customer financial and demographic information. The project uses XGBoost for classification and provides an interactive Streamlit web application for risk prediction.

## Problem Statement
Financial institutions need accurate credit risk assessment models to identify customers who are likely to default on loans. This project builds a predictive model to classify applicants into high-risk and low-risk categories.

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- Jupyter Notebook

## Project Workflow

1. Data Loading & Exploration
2. Data Cleaning and Preprocessing
3. Feature Engineering
4. Model Training
5. Model Evaluation
6. Model Deployment using Streamlit

## Feature Engineering
Created additional financial indicators:
- Credit to Income Ratio
- Annuity to Income Ratio
- Credit Term
- Age
- Employment Years

## Machine Learning Model
- Algorithm: XGBoost Classifier
- Task: Binary Classification
- Output: Probability of Loan Default

## Project Structure
Credit-Risk-Prediction-ML/
│
├── app.py
├── models/
│ ├── credit_risk_xgb_model.pkl
│ └── feature_columns.pkl
├── notebooks/
│ └── 01_Data_Understanding.ipynb
├── requirements.txt
└── README.md

## How to Run

Install dependencies:
pip install -r requirements.txt

Run Streamlit app:
streamlit run app.py

## Deployment
The trained model is integrated with a Streamlit application where users can input applicant details and receive credit risk predictions.

## Future Improvements
- Hyperparameter tuning
- Model explainability using SHAP
- Deployment on cloud platforms
- Real-time prediction API