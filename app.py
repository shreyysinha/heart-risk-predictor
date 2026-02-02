import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="🫀",
    layout="centered"
)

st.title("🫀 Heart Disease Risk Prediction")
st.markdown("Fill the details below to check heart disease risk")

# -----------------------------
# Load model (cached → faster)
# -----------------------------
@st.cache_resource
def load_files():
    BASE_DIR = os.path.dirname(__file__)

    model = joblib.load(os.path.join(BASE_DIR, "KNN_heart.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
    cols = joblib.load(os.path.join(BASE_DIR, "columns.pkl"))

    return model, scaler, cols


model, scaler, expected_columns = load_files()

# -----------------------------
# User Inputs
# -----------------------------
age = st.slider("Age", 18, 100, 40)

sex = st.selectbox("Sex", ["M", "F"])

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "TA", "ASY"]
)

resting_bp = st.number_input(
    "Resting Blood Pressure (mm Hg)", 80, 200, 120
)

cholesterol = st.number_input(
    "Cholesterol (mg/dL)", 100, 600, 200
)

fasting_bs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dL", [0, 1]
)

resting_ecg = st.selectbox(
    "Resting ECG", ["Normal", "ST", "LVH"]
)

max_hr = st.slider("Max Heart Rate", 60, 220, 150)

exercise_angina = st.selectbox(
    "Exercise-Induced Angina", ["Y", "N"]
)

oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)

st_slope = st.selectbox(
    "ST Slope", ["Up", "Flat", "Down"]
)

# -----------------------------
# Preprocessing function
# -----------------------------
def preprocess_input(raw_input):
    df = pd.DataFrame([raw_input])

    # Add missing columns
    for col in expected_columns:
        if col not in df.columns:
            df[col] = 0

    # Correct order
    df = df[expected_columns]

    return scaler.transform(df)


# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Risk"):

    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    scaled_input = preprocess_input(raw_input)

    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0][1]

    st.subheader("Result")

    if prediction == 1:
        st.error(f"⚠️ High Risk of Heart Disease\n\nRisk Probability: {probability*100:.2f}%")
    else:
        st.success(f"✅ Low Risk of Heart Disease\n\nRisk Probability: {probability*100:.2f}%")

