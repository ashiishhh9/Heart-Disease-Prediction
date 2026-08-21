import streamlit as st
import pandas as pd
import joblib


# Import all the model and scaler and columns selected for the prediction
model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns_selected.pkl")

# Collect the data

# CREATE THE UI
st.title("Heart Disease Prediction")
st.markdown("Provide the following data")

# Get Data
age = st.slider("Age", 10, 100, 40)
sex = st.selectbox("Sex", ["Male", "Female"])
chest_pain_type = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"])
resting_blood_pressure = st.number_input("Resting Blood Pressure", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
fasting_blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"])
rest_ecg = st.selectbox("Resting Electrocardiographic Results", ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
max_heart_rate = st.slider("Maximum Heart Rate Achieved", 60, 220, 150)
exercise_induced_angina = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
oldpeak = st.number_input("Oldpeak (ST depression induced by exercise relative to rest)", 0.0, 10.0, 1.0)
st_slope = st.selectbox("Slope of the peak exercise ST segment", ["Upsloping", "Flat", "Downsloping"])


if st.button("Predict"):
    # Create a DataFrame from the input data
    raw_input = {
        "age": [age],
        "sex": [sex],
        "chest_pain_type": [chest_pain_type],
        "resting_blood_pressure": [resting_blood_pressure],
        "cholesterol": [cholesterol],
        "fasting_blood_sugar": [fasting_blood_sugar],
        "rest_ecg": [rest_ecg],
        "max_heart_rate": [max_heart_rate],
        "exercise_induced_angina": [exercise_induced_angina],
        "oldpeak": [oldpeak],
        "st_slope": [st_slope]
    }

    # Build the DataFrame
    input_df = pd.DataFrame(raw_input)

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

# Scale the input data
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.error("The model predicts that you have heart disease.") 
    else:
        st.success("You do not have heart disease. :)")


