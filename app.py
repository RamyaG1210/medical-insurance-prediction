
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="InsureAI | Medical Cost Predictor",
    page_icon="🏥",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: #0b1020;
    color: #f1f5f9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

[data-testid="stSidebar"] {
    background: #111a2e;
    border-right: 1px solid #263451;
}

.hero {
    background: linear-gradient(120deg, #172554, #312e81, #164e63);
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 25px;
    border: 1px solid #405080;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #cbd5e1;
    font-size: 16px;
}

.section-card {
    background: #151f35;
    padding: 24px;
    border-radius: 16px;
    border: 1px solid #293956;
    margin-bottom: 18px;
}

.result-card {
    background: linear-gradient(135deg, #172554, #312e81);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #6366f1;
    text-align: center;
    margin-top: 20px;
}

.result-card h2 {
    color: #c7d2fe;
    font-size: 18px;
}

.result-card h1 {
    color: white;
    font-size: 42px;
}

.small-text {
    color: #94a3b8;
    font-size: 13px;
}

div.stButton > button {
    background: linear-gradient(90deg, #6366f1, #06b6d4);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    color: white;
    border: 1px solid #a5b4fc;
}

h1, h2, h3 {
    color: #f8fafc;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    with open(BASE_DIR / "linear_model.pkl", "rb") as f:
        lr = pickle.load(f)

    with open(BASE_DIR / "random_forest_model.pkl", "rb") as f:
        rf = pickle.load(f)

    return lr, rf


try:
    lr_model, rf_model = load_models()
except Exception as e:
    st.error("Model loading failed. Please check model files and versions.")
    st.code(str(e))
    st.stop()


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🏥 InsureAI")
    st.caption("MEDICAL ANALYTICS PLATFORM")
    st.divider()

    st.markdown("### Navigation")
    st.markdown("📊 Prediction Dashboard")
    st.markdown("🧮 Cost Estimator")
    st.divider()

    st.markdown("### About")
    st.caption(
        "An intelligent machine learning application "
        "for estimating medical insurance charges."
    )

    st.divider()
    st.caption("Powered by Machine Learning")


# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>🏥 Medical Insurance Predictor</h1>
    <p>Smart healthcare analytics | AI-powered cost estimation</p>
</div>
""", unsafe_allow_html=True)


# ---------------- DASHBOARD INFO ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Prediction Type", "Insurance Cost")

with col2:
    st.metric("ML Models", "02")

with col3:
    st.metric("Platform", "InsureAI")


st.divider()

st.markdown("## 👤 Patient Information")
st.caption("Enter the details below to estimate medical insurance charges.")


# ---------------- INPUT FORM ----------------
with st.form("insurance_form"):

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown("### Personal Details")

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=30
        )

        sex = st.selectbox(
            "Gender",
            ["male", "female"]
        )

        children = st.number_input(
            "Number of Children",
            min_value=0,
            max_value=10,
            value=1
        )

    with right:
        st.markdown("### Health Details")

        bmi = st.number_input(
            "BMI",
            min_value=10.0,
            max_value=60.0,
            value=25.5,
            step=0.1
        )

        smoker = st.selectbox(
            "Smoking Status",
            ["no", "yes"]
        )

        region = st.selectbox(
            "Residential Region",
            ["southeast", "southwest", "northeast", "northwest"]
        )

    st.divider()

    model_choice = st.selectbox(
        "Select Prediction Model",
        ["Random Forest", "Linear Regression"]
    )

    submitted = st.form_submit_button(
        "✨  Predict Insurance Cost",
        use_container_width=True
    )


# ---------------- PREDICTION ----------------
if submitted:

    user_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])

    model = (
        rf_model
        if model_choice == "Random Forest"
        else lr_model
    )

    prediction = model.predict(user_data)[0]

    st.markdown("""
    <div class="result-card">
        <h2>YOUR ESTIMATED INSURANCE COST</h2>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="result-card">
            <h2>Estimated Medical Insurance Charges</h2>
            <h1>${prediction:,.2f}</h1>
            <p style="color:#cbd5e1;">
                Prediction generated successfully
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.success("Prediction completed successfully!")

    st.markdown("### 📋 Prediction Summary")

    summary_col1, summary_col2, summary_col3 = st.columns(3)

    summary_col1.metric("Age", f"{age} years")
    summary_col2.metric("BMI", f"{bmi:.1f}")
    summary_col3.metric("Model Used", model_choice)

    st.info(
        "This prediction is an estimated value based on "
        "the trained dataset. It is not an actual insurance quote."
    )

else:
    st.markdown("""
    <div class="section-card">
        <h3>✨ Ready to estimate?</h3>
        <p style="color:#94a3b8;">
            Enter patient information and click the prediction
            button to view the estimated insurance charges.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------
st.divider()

st.markdown("""
<div style="text-align:center; color:#64748b; padding:15px;">
    <p>InsureAI | Medical Insurance Cost Prediction</p>
    <p>Academic Machine Learning Project</p>
</div>
""", unsafe_allow_html=True)

