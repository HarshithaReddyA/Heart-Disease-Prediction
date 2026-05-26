import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import joblib

# ================= LOAD MODEL FILES =================

model = joblib.load('heart_disease_model.pkl')
scaler = joblib.load('scaler.pkl')
feature_names = joblib.load('feature_names.pkl')

# ================= PAGE SETTINGS =================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# ================= TITLE =================

st.title("❤️ Heart Disease Prediction System")

st.write(
    "Enter patient health details below to predict the risk of heart disease."
)

# ================= SIDEBAR INPUTS =================

st.sidebar.header("Patient Health Details")

male = st.sidebar.selectbox("Gender", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")

age = st.sidebar.slider("Age", 20, 100, 45)

education = st.sidebar.slider("Education Level", 1, 4, 2)

currentSmoker = st.sidebar.selectbox("Current Smoker", [0, 1])

cigsPerDay = st.sidebar.slider("Cigarettes Per Day", 0, 70, 5)

BPMeds = st.sidebar.selectbox("BP Medication", [0, 1])

prevalentStroke = st.sidebar.selectbox("Previous Stroke", [0, 1])

prevalentHyp = st.sidebar.selectbox("Hypertension", [0, 1])

diabetes = st.sidebar.selectbox("Diabetes", [0, 1])

totChol = st.sidebar.slider("Total Cholesterol", 100, 700, 200)

sysBP = st.sidebar.slider("Systolic BP", 80, 250, 120)

diaBP = st.sidebar.slider("Diastolic BP", 40, 150, 80)

BMI = st.sidebar.slider("BMI", 10.0, 50.0, 25.0)

heartRate = st.sidebar.slider("Heart Rate", 40, 200, 75)

glucose = st.sidebar.slider("Glucose Level", 40, 400, 100)

# ================= USER INPUT DATA =================

input_data = {
    'male': male,
    'age': age,
    'education': education,
    'currentSmoker': currentSmoker,
    'cigsPerDay': cigsPerDay,
    'BPMeds': BPMeds,
    'prevalentStroke': prevalentStroke,
    'prevalentHyp': prevalentHyp,
    'diabetes': diabetes,
    'totChol': totChol,
    'sysBP': sysBP,
    'diaBP': diaBP,
    'BMI': BMI,
    'heartRate': heartRate,
    'glucose': glucose
}

# Convert to DataFrame
input_df = pd.DataFrame([input_data])

# Ensure feature order matches training
input_df = input_df[feature_names]

# ================= PREDICTION =================

if st.button("Predict Heart Disease Risk"):

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    # Probability
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("🔴 High Risk of Heart Disease")
    else:
        st.success("🟢 Low Risk of Heart Disease")

    st.write(f"### Probability of Heart Disease: {probability * 100:.2f}%")

    # ================= VISUALIZATION =================

    st.subheader("Patient Health Parameters")

    fig, ax = plt.subplots(figsize=(12, 5))

    sns.barplot(
        x=input_df.columns,
        y=input_df.iloc[0].values,
        hue=input_df.columns,
        palette='coolwarm',
        legend=False,
        ax=ax
    )

    plt.xticks(rotation=45)

    st.pyplot(fig)

# ================= DATASET VISUALIZATIONS =================

st.subheader("Dataset Analysis")

# Load dataset
data = pd.read_csv(r"C:\Users\Harshitha Reddy\OneDrive\Documents\RTP_Project\New\framingham.csv")

# Fill missing values
data.fillna(data.mean(), inplace=True)

# Correlation Heatmap
st.write("### Correlation Heatmap")

fig2, ax2 = plt.subplots(figsize=(14, 8))

sns.heatmap(
    data.corr(),
    annot=True,
    cmap='coolwarm',
    fmt=".2f",
    ax=ax2
)

st.pyplot(fig2)

# Age vs Cholesterol
st.write("### Age vs Cholesterol")

fig3, ax3 = plt.subplots(figsize=(10, 5))

sns.scatterplot(
    x=data['age'],
    y=data['totChol'],
    hue=data['TenYearCHD'],
    palette='coolwarm',
    alpha=0.7,
    ax=ax3
)

st.pyplot(fig3)