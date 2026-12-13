
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# Load model
model = joblib.load("churn_model.pkl")

# Sidebar
st.sidebar.title("About Project")
st.sidebar.write("Customer Churn Prediction")
st.sidebar.write("Machine Learning Algorithm: Logistic Regression")
st.sidebar.write("Purpose: Identify customers who may leave a company.")

# Main heading
st.title("📊 Customer Churn Prediction")
st.write("Analyze customer details and predict the possibility of churn.")

st.divider()

# Customer details
st.subheader("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Customer Age", 18, 100, 30)

    monthly_charges = st.number_input(
        "Monthly Charges", 0, 1000, 50
    )

with col2:
    tenure = st.number_input(
        "Tenure (Months)", 0, 120, 12
    )

    support_calls = st.number_input(
        "Support Calls", 0, 50, 2
    )

st.divider()

# Prediction
if st.button("🔍 Predict Customer Churn", use_container_width=True):

    customer = pd.DataFrame([{
        "Age": age,
        "Monthly_Charges": monthly_charges,
        "Tenure": tenure,
        "Support_Calls": support_calls
    }])

    prediction = model.predict(customer)
    probability = model.predict_proba(customer)[0][1]

    st.subheader("Prediction Results")

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction[0] == 1:
        st.error("⚠️ High Risk: Customer is likely to leave.")
    else:
        st.success("✅ Low Risk: Customer is likely to stay.")

st.divider()

st.caption("Built using Python, Streamlit and Scikit-learn.")
