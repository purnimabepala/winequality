import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="centered"
)

# ---------------- BACKGROUND + BLACK FONT ----------------
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://i.pinimg.com/originals/32/07/3d/32073d8308867fdf0728154cd345591d.jpg");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
}

/* Card background */
.main {
    background-color: rgba(255, 255, 255, 0.85);
    padding: 20px;
    border-radius: 15px;
}

/* Black text everywhere */
h1, h2, h3, h4, h5, h6, p, label, span {
    color: black !important;
}

/* Input labels */
div[data-testid="stNumberInput"] label {
    color: black !important;
}

/* Button styling */
div.stButton > button {
    background-color: black;
    color: white;
    font-weight: bold;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL & SCALER ----------------
model = pickle.load(open("finalized_RFmodel.sav", "rb"))
scaler = pickle.load(open("scaler_model", "rb"))

# ---------------- TITLE ----------------
st.title("🍷 Wine Quality Prediction")
st.write("Predict wine quality using Machine Learning")

st.markdown("---")

# ---------------- INPUT FORM ----------------
with st.form("wine_form"):
    col1, col2 = st.columns(2)

    with col1:
        fixed_acidity = st.number_input("Fixed Acidity", 0.0, 20.0, 7.4)
        volatile_acidity = st.number_input("Volatile Acidity", 0.0, 2.0, 0.7)
        citric_acid = st.number_input("Citric Acid", 0.0, 1.0, 0.0)
        residual_sugar = st.number_input("Residual Sugar", 0.0, 10.0, 0.64)
        chlorides = st.number_input("Chlorides", 0.0, 1.0, 0.09)
        free_sulfur = st.number_input("Free Sulfur Dioxide", 0.0, 100.0, 56.0)

    with col2:
        total_sulfur = st.number_input("Total Sulfur Dioxide", 0.0, 300.0, 98.0)
        density = st.number_input("Density", 0.9, 1.5, 1.0)
        pH = st.number_input("pH Value", 0.0, 14.0, 3.0)
        sulphates = st.number_input("Sulphates", 0.0, 10.0, 0.68)
        alcohol = st.number_input("Alcohol (%)", 0.0, 20.0, 5.3)

    submit = st.form_submit_button("🔍 Predict Wine Quality")

# ---------------- PREDICTION ----------------
if submit:
    input_data = pd.DataFrame([[ 
        fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
        chlorides, free_sulfur, total_sulfur, density, pH,
        sulphates, alcohol
    ]], columns=[
        'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
        'chlorides', 'free sulfur dioxide', 'total sulfur dioxide',
        'density', 'pH', 'sulphates', 'alcohol'
    ])

    scaled_input = scaler.transform(input_data)
    prediction = int(round(model.predict(scaled_input)[0]))

    st.markdown("---")

    if prediction >= 7:
        st.success(f"Excellent Wine Quality: {prediction}")
    elif prediction >= 5:
        st.info(f"Average Wine Quality: {prediction}")
    else:
        st.error(f"Poor Wine Quality: {prediction}")

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    "<center><small>Wine Quality Prediction App | Machine Learning Project</small></center>",
    unsafe_allow_html=True
)
