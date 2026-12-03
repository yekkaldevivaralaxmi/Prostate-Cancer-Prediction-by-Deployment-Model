
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("prostate_model.pkl")

st.set_page_config(
    page_title="Prostate Cancer Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Prostate Cancer Prediction")
st.write("Enter the sample patient details below.")

st.warning(
    "Educational demonstration only. This model uses synthetic data "
    "and must not be used for medical diagnosis or treatment decisions."
)

st.subheader("Patient Information")

age = st.number_input("Age", min_value=18, max_value=100, value=50)

psa = st.number_input(
    "PSA (ng/mL)", min_value=0.0, max_value=200.0,
    value=5.0, step=0.1
)

volume = st.number_input(
    "Prostate Volume (mL)", min_value=1.0,
    max_value=300.0, value=40.0, step=0.1
)

psa_density = st.number_input(
    "PSA Density", min_value=0.0,
    max_value=10.0, value=0.125, step=0.001
)

dre = st.selectbox("DRE Abnormal", [0, 1])
family = st.selectbox("Family History", [0, 1])
biopsy = st.selectbox("Previous Biopsy", [0, 1])

ipss = st.number_input(
    "IPSS Score", min_value=0, max_value=35, value=10
)

free_psa = st.number_input(
    "Free PSA Ratio", min_value=0.0,
    max_value=1.0, value=0.25, step=0.01
)

if st.button("Predict"):
    input_data = pd.DataFrame([{
        "Age": age,
        "PSA_ng_mL": psa,
        "Prostate_Volume_mL": volume,
        "PSA_Density": psa_density,
        "DRE_Abnormal": dre,
        "Family_History": family,
        "Previous_Biopsy": biopsy,
        "IPSS_Score": ipss,
        "Free_PSA_Ratio": free_psa
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Model Output")

    st.write(f"Predicted class: **{prediction}**")
    st.write(f"Model probability for class 1: **{probability:.2%}**")

    st.info(
        "Class 0 and Class 1 are labels from the synthetic dataset, "
        "not a medical diagnosis."
    )
