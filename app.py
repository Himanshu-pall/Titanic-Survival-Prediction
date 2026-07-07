import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

# Page Configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

# Title
st.title("🚢 Titanic Survival Prediction")
st.subheader("Developed by Himanshu Prashar")
st.markdown("---")

st.info(
    "This Machine Learning application predicts whether a passenger "
    "would have survived the Titanic disaster based on passenger details."
)

st.header("Passenger Details")

# User Inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])

sex = st.selectbox("Gender", ["Male", "Female"])

age = st.number_input(
    "Age",
    min_value=0,
    max_value=100,
    value=25
)

sibsp = st.number_input(
    "Number of Siblings/Spouses",
    min_value=0,
    value=0
)

parch = st.number_input(
    "Number of Parents/Children",
    min_value=0,
    value=0
)

fare = st.number_input(
    "Fare",
    min_value=0.0,
    value=30.0
)

embarked = st.selectbox(
    "Port of Embarkation",
    ["Cherbourg", "Queenstown", "Southampton"]
)

alone = st.selectbox(
    "Travelling Alone",
    ["Yes", "No"]
)

# Encoding

sex = 1 if sex == "Male" else 0

if embarked == "Cherbourg":
    embarked = 0
elif embarked == "Queenstown":
    embarked = 1
else:
    embarked = 2

alone = 1 if alone == "Yes" else 0

# Prediction Button

if st.button("Predict Survival"):

    input_data = np.array([[pclass,
                            sex,
                            age,
                            sibsp,
                            parch,
                            fare,
                            embarked,
                            alone]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    st.markdown("---")

    if prediction[0] == 1:
        st.success("🎉 Prediction: Passenger Survived")
        st.balloons()
    else:
        st.error("❌ Prediction: Passenger Did Not Survive")

st.markdown("---")
st.caption("Built using Streamlit, Scikit-learn and Python")