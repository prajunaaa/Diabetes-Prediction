import streamlit as st
import numpy as np
import pickle

# Load trained model and scaler
with open("models/svm_model.pkl", "rb") as f:
    classifier, scaler = pickle.load(f)

# Streamlit page title
st.title("Diabetes Prediction App")
st.write("Enter the patient data below to predict if they are diabetic or not:")

# Input fields
pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.number_input("Glucose", min_value=0, max_value=200, value=120)
blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=150, value=70)
skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulin", min_value=0, max_value=900, value=79)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
age = st.number_input("Age", min_value=1, max_value=120, value=30)

# Predict button
if st.button("Predict"):
    input_data = (pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age)
    input_array = np.asarray(input_data).reshape(1, -1)
    std_data = scaler.transform(input_array)
    prediction = classifier.predict(std_data)
    
    if prediction[0] == 0:
        st.success("The person is **Not Diabetic** ✅")
    else:
        st.error("The person is **Diabetic** ❌")
