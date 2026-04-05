import streamlit as st
import pandas as pd
import logging
import sys

import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.predict_model import load_models, predict


# Logging
logging.basicConfig(
    filename="logs/app.log",
    level=logging.ERROR,
    format="%(asctime)s:%(levelname)s:%(message)s"
)

st.title("Loan Eligibility Prediction")

st.write("Enter applicant details to predict loan approval using 3 models.")

# -----------------------------
# INPUTS (adjust based on your dataset)
# -----------------------------
def user_input_features():
    try:
        # --- Numerical Inputs ---
        ApplicantIncome = st.number_input("Applicant Income", value=1958.0)
        CoapplicantIncome = st.number_input("Coapplicant Income", value=2436.0)
        LoanAmount = st.number_input("Loan Amount", value=131.0)
        Loan_Amount_Term = st.number_input("Loan Amount Term", value=360.0)
        Credit_History = st.radio("Credit History", [0.0, 1.0], index=1)

        # --- Categorical Inputs (Single choice → One-hot encoding) ---

        # Gender
        gender = st.radio("Gender", ["Female", "Male"])
        Gender_Female = 1 if gender == "Female" else 0
        Gender_Male = 1 if gender == "Male" else 0

        # Married
        married = st.radio("Marital Status", ["No", "Yes"])
        Married_No = 1 if married == "No" else 0
        Married_Yes = 1 if married == "Yes" else 0

        # Dependents
        dependents = st.radio("Dependents", ["0", "1", "2", "3+"])
        Dependents_0 = 1 if dependents == "0" else 0
        Dependents_1 = 1 if dependents == "1" else 0
        Dependents_2 = 1 if dependents == "2" else 0
        Dependents_3_plus = 1 if dependents == "3+" else 0

        # Education
        education = st.radio("Education", ["Graduate", "Not Graduate"])
        Education_Graduate = 1 if education == "Graduate" else 0
        Education_Not_Graduate = 1 if education == "Not Graduate" else 0

        # Self Employed
        self_employed = st.radio("Self Employed", ["No", "Yes"])
        Self_Employed_No = 1 if self_employed == "No" else 0
        Self_Employed_Yes = 1 if self_employed == "Yes" else 0

        # Property Area (as you requested)
        property_area = st.radio("Property Area", ["Rural", "Semiurban", "Urban"])
        Property_Area_Rural = 1 if property_area == "Rural" else 0
        Property_Area_Semiurban = 1 if property_area == "Semiurban" else 0
        Property_Area_Urban = 1 if property_area == "Urban" else 0

# --- Final Input List (ORDER MUST MATCH TRAINING) ---
        data = [
            ApplicantIncome,
            CoapplicantIncome,
            LoanAmount,
            Loan_Amount_Term,
            Credit_History,
            Gender_Female,
            Gender_Male,
            Married_No,
            Married_Yes,
            Dependents_0,
            Dependents_1,
            Dependents_2,
            Dependents_3_plus,
            Education_Graduate,
            Education_Not_Graduate,
            Self_Employed_No,
            Self_Employed_Yes,
            Property_Area_Rural,
            Property_Area_Semiurban,
            Property_Area_Urban
        ]


        return pd.DataFrame([data])

    except Exception as e:
        logging.error(f"Input error: {e}")
        st.error("Error in inputs")

# -----------------------------
# PREDICTION
# -----------------------------
input_df = user_input_features()

if st.button("Predict Loan Eligibility"):
    try:
        lr_model, dt_model, rf_model = load_models()

        lr_pred = predict(lr_model, input_df)
        dt_pred = predict(dt_model, input_df)
        rf_pred = predict(rf_model, input_df)

        def format_output(pred):
            return "Approved" if pred[0] == 1 else "Rejected"

        st.subheader("Predictions")

        st.write(f"Logistic Regression: {format_output(lr_pred)}")
        st.write(f"Decision Tree: {format_output(dt_pred)}")
        st.write(f"Random Forest: {format_output(rf_pred)}")

    except Exception as e:
        logging.error(f"Prediction error: {e}")
        st.error("Prediction failed. Check logs.")