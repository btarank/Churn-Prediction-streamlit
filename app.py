import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load model and columns
model = joblib.load("churn_rf_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.title("Churn Prediction App")
st.divider()
st.write("Please enter values and click Predict to get churn prediction.")
st.divider()

# User inputs
age = st.number_input("Enter Age", min_value=10, max_value=100, value=30)
tenure = st.number_input("Enter Tenure (months)", min_value=0, max_value=130, value=30)
monthlycharge = st.number_input("Enter Monthly Charges", min_value=30, max_value=150)
gender = st.selectbox("Enter Gender", ["Male", "Female"])

predictbutton = st.button("Predict")

if predictbutton:
    # Create raw input dictionary
    input_data = {
        "Age": age,
        "Tenure": tenure,
        "MonthlyCharges": monthlycharge,
        "Gender_Female": 1 if gender == "Female" else 0,
        "Gender_Male": 1 if gender == "Male" else 0
    }

    # Create dataframe with correct columns
    input_df = pd.DataFrame([input_data])

    # Align with training columns
    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    # Predict (NO SCALING)
    prediction = model.predict(input_df)[0]
    result = "Yes" if prediction == 1 else "No"

    st.success(f"Predicted Churn: {result}")

else:
    st.info("Please enter values and click Predict")
