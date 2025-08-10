import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("poverty_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Poverty Status Prediction")
st.write("Enter family details to predict if they are Above or Below Poverty Line.")

# Example numeric inputs (replace with your actual features)
income = st.number_input("Monthly Income (in ₹)", min_value=0.0)
family_size = st.number_input("Family Size", min_value=1)
education_years = st.number_input("Years of Education (Head of Family)", min_value=0)
assets = st.number_input("Number of Assets Owned", min_value=0)

if st.button("Predict Poverty Status"):
    # Create input array
    X_input = np.array([[income, family_size, education_years, assets]])
    
    # Scale input
    X_scaled = scaler.transform(X_input)
    
    # Predict
    prediction = model.predict(X_scaled)[0]
    
    # Show result
    if prediction == 1:
        st.success("✅ Above Poverty Line")
    else:
        st.error("⚠️ Below Poverty Line")