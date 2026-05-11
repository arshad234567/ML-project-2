import streamlit as st
import joblib
import numpy as np

# =========================
# Load Model + Scaler
# =========================

model_rest = joblib.load("artifacts/model_rest.joblib")
scaler_rest = joblib.load("artifacts/scaler_rest.joblib")

scaler = scaler_rest["scaler"]

# =========================
# Page Config
# =========================

st.set_page_config(
    page_title="Healthcare Premium Prediction",
    layout="centered"
)

st.title("Healthcare Premium Prediction")

st.write("Enter customer details")

# =========================
# Inputs
# =========================

age = st.number_input("Age", 1, 100, 25)

dependants = st.number_input(
    "Number of Dependants",
    0,
    10,
    0
)

income_lakhs = st.number_input(
    "Income in Lakhs",
    0.0,
    100.0,
    5.0
)

insurance_plan = st.selectbox(
    "Insurance Plan",
    [0, 1, 2]
)

genetical_risk = st.selectbox(
    "Genetical Risk",
    [0, 1, 2]
)

normalized_risk_score = st.slider(
    "Normalized Risk Score",
    0.0,
    1.0,
    0.5
)

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

region = st.selectbox(
    "Region",
    ["Northeast", "Northwest", "Southeast", "Southwest"]
)

marital_status = st.selectbox(
    "Marital Status",
    ["Married", "Unmarried"]
)

bmi_category = st.selectbox(
    "BMI Category",
    ["Normal", "Obesity", "Overweight", "Underweight"]
)

smoking_status = st.selectbox(
    "Smoking Status",
    ["No Smoking", "Occasional", "Regular"]
)

employment_status = st.selectbox(
    "Employment Status",
    ["Unemployed", "Salaried", "Self-Employed"]
)

# =========================
# Encoding
# =========================

gender_male = 1 if gender == "Male" else 0

region_northwest = 1 if region == "Northwest" else 0
region_southeast = 1 if region == "Southeast" else 0
region_southwest = 1 if region == "Southwest" else 0

marital_unmarried = 1 if marital_status == "Unmarried" else 0

bmi_obesity = 1 if bmi_category == "Obesity" else 0
bmi_overweight = 1 if bmi_category == "Overweight" else 0
bmi_underweight = 1 if bmi_category == "Underweight" else 0

smoking_occasional = 1 if smoking_status == "Occasional" else 0
smoking_regular = 1 if smoking_status == "Regular" else 0

employment_salaried = 1 if employment_status == "Salaried" else 0
employment_self = 1 if employment_status == "Self-Employed" else 0

# =========================
# Prediction
# =========================

if st.button("Predict Premium"):

    try:

        # First scale required columns
        scale_input = np.array([[
            age,
            dependants,
            0,  # dummy income_level (dropped later)
            income_lakhs,
            insurance_plan,
            genetical_risk
        ]])

        scaled = scaler.transform(scale_input)

        # Final 18 features
        final_features = np.array([[
            scaled[0][0],  # age
            scaled[0][1],  # dependants
            scaled[0][3],  # income_lakhs
            scaled[0][4],  # insurance_plan
            scaled[0][5],  # genetical_risk
            normalized_risk_score,

            gender_male,

            region_northwest,
            region_southeast,
            region_southwest,

            marital_unmarried,

            bmi_obesity,
            bmi_overweight,
            bmi_underweight,

            smoking_occasional,
            smoking_regular,

            employment_salaried,
            employment_self
        ]])

        prediction = model_rest.predict(final_features)

        st.success(
            f"Predicted Yearly Premium: ₹ {prediction[0]:,.2f}"
        )

        monthly = prediction[0] / 12

        st.info(
            f"Estimated Monthly Premium: ₹ {monthly:,.2f}"
        )

    except Exception as e:
        st.error(f"Error: {e}")