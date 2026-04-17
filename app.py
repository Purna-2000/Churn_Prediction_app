import streamlit as st
import pandas as pd
import joblib

st.title("Churn Prediction ")
model=joblib.load("Churn_pipeline.pkl")


# Categorical Inputs
gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])

phone = st.selectbox("Phone Service", ["Yes", "No"])
multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])

stream_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
stream_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

# Numerical Inputs
tenure = st.number_input("Tenure Months", min_value=0, max_value=72, value=12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=1000.0)

input_data = pd.DataFrame([{
    "Gender": gender,
    "Senior_Citizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "Tenure_Months": tenure,
    "Phone_Service": phone,
    "Multiple_Lines": multiple,
    "Internet_Service": internet,
    "Online_Security": online_security,
    "Online_Backup": online_backup,
    "Device_Protection": device_protection,
    "Tech_Support": tech_support,
    "Streaming_TV": stream_tv,
    "Streaming_Movies": stream_movies,
    "Contract": contract,
    "Paperless_Billing": paperless,
    "Payment_Method": payment,
    "Monthly_Charges": monthly_charges,
    "Total_Charges": total_charges
}])

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    st.write(f"Churn Probability:{probability:.2%}")
    
    if probability>=0.7:
       st.warning("High ")
    elif probability >= 0.4:
        st.info("Medium churn risk")
    else:
        st.success("Low churn risk")

    if prediction == 1:
        st.error("Customer is likely to churn")
    else:
        st.success("Customer is likely to stay")
