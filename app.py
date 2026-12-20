
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "models" / "linear_model.pkl", "rb") as f:
    lr_model = pickle.load(f)

with open(BASE_DIR / "models" / "random_forest_model.pkl", "rb") as f:
    rf_model = pickle.load(f)

st.set_page_config(page_title="Medical Insurance Prediction", page_icon="🏥")

st.title("🏥 Medical Insurance Cost Prediction")
st.write("Enter your details to predict medical insurance charges.")

age = st.number_input("Age", min_value=18, max_value=100, value=30)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.5)
children = st.number_input("Number of Children", min_value=0, max_value=10, value=1)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox(
    "Region",
    ["southeast", "southwest", "northeast", "northwest"]
)

model_choice = st.selectbox(
    "Select Model",
    ["Random Forest", "Linear Regression"]
)

if st.button("Predict Insurance Charges"):
    user_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])

    model = rf_model if model_choice == "Random Forest" else lr_model
    prediction = model.predict(user_data)[0]

    st.success("Prediction completed!")
    st.subheader("Estimated Insurance Charges")
    st.title(f"${prediction:,.2f}")
    st.info("This is an estimate, not an actual insurance quote.")
