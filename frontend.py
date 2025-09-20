import streamlit as st 
import requests

API_URL = "http://127.0.0.1:8000/docs#/default/predict"

st.title("Insurance Premium category Prdictor")

st.markdown("Enter your details below:")

# Input fields
age= st.number_input("Age", min_value=1, max_value=119, value=30)
gender= st.selectbox("what is your gender", options=["Male", "Female", "Others"])
bmi = st.number_input("what is your bmi", min_value=1, max_value=40)
children= st.number_input("how many chidrens you have?", min_value=0, max_value=4)
smoker = st.selectbox("Are you a smoker", options=[True, False])
region = st.selectbox("which region are you belongs to", options=["northeast","northwest","southeast","southwest"])
expenses = st.number_input("How much expenses you do per month", min_value=0, max_value=5000000)
    

input_data ={
        age: age,
        gender: gender,
        bmi : bmi,
        children: children,
        smoker : smoker,
        region : region,
        expenses : expenses
    }
    
if st.button("predict Premium Category"):
    response = requests.post(API_URL, json=input_data)
    if response.status_code == 200:
        result = response.json()
        st.success(f"Predicted Insurance Premium category: **{result['predicted_category']}**")
    else:
        st.error(f"API Error: Could not connect to the fastAPI server. Make sure it's running on port 8000.")
