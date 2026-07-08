import streamlit as st
import pandas as pd
import pickle

# Load model
with open("employee_attrition_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load single LabelEncoder
with open("label_encoders.pkl", "rb") as file:
    label_encoder = pickle.load(file)

st.title("Employee Attrition Prediction")

age = st.number_input("Age", 18, 65, 30)

department = st.selectbox("Department", ["HR", "Sales", "IT"])

jobrole = st.selectbox(
    "Job Role",
    ["Manager", "Sales Executive", "Developer", "HR"]
)

monthlyincome = st.number_input("Monthly Income", min_value=1000, value=5000)

jobsatisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4])

overtime = st.selectbox("OverTime", ["No", "Yes"])

yearsatcompany = st.number_input("Years At Company", min_value=0, value=5)

distancefromhome = st.number_input("Distance From Home", min_value=1, value=10)

education = st.selectbox("Education", [1, 2, 3, 4, 5])

# Encode categorical values
department = label_encoder.fit_transform([department])[0]
jobrole = label_encoder.fit_transform([jobrole])[0]
overtime = label_encoder.fit_transform([overtime])[0]

if st.button("Predict"):

    input_data = pd.DataFrame({
        "Age": [age],
        "Department": [department],
        "JobRole": [jobrole],
        "MonthlyIncome": [monthlyincome],
        "JobSatisfaction": [jobsatisfaction],
        "OverTime": [overtime],
        "YearsAtCompany": [yearsatcompany],
        "DistanceFromHome": [distancefromhome],
        "Education": [education]
    })

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("Employee is likely to leave the company.")
    else:
        st.success("Employee is likely to stay in the company.")
