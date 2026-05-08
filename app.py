import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("lung_model.pkl")
scaler = joblib.load("scaler.pkl")

# Title
st.title("🫁 Lung Cancer Prediction App")

st.write("Enter patient details")

# Inputs
age = st.number_input("Age", 1, 100, 30)

smokes = st.number_input("Smokes Level", 0, 30, 0)

areaq = st.number_input("AreaQ Pollution Level", 0, 10, 0)

alkhol = st.number_input("Alcohol Level", 0, 10, 0)

# Create dataframe
input_data = pd.DataFrame([[
    age,
    smokes,
    areaq,
    alkhol
]])

# Scale input
input_scaled = scaler.transform(input_data)

# Prediction
if st.button("Predict"):

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Lung Cancer")

    else:
        st.success("✅ Low Risk of Lung Cancer")