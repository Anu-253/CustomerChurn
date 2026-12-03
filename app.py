import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="centered")

MODEL_PATH = Path(__file__).parent / "churn_model.joblib"

@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)

st.title("Customer Churn Prediction")
st.write(
    "Enter customer behaviour details to estimate the churn label using "
    "the Decision Tree model trained in the accompanying notebook."
)
st.info(
    "Demo limitation: the supplied case study creates 200 synthetic records. "
    "This app demonstrates deployment and does not provide a validated real-world churn forecast."
)

try:
    artifact = load_artifact()
    model = artifact["model"]
    features = artifact["features"]
except Exception as exc:
    st.error("Could not load churn_model.joblib. Run the notebook first and place the saved model beside app.py.")
    st.exception(exc)
    st.stop()

with st.form("customer_form"):
    age = st.slider("Age", min_value=18, max_value=64, value=30)
    time_on_site = st.number_input(
        "Time spent on website (minutes)", min_value=0.0, max_value=120.0,
        value=8.0, step=0.5
    )
    past_purchases = st.number_input(
        "Number of past purchases", min_value=1, max_value=100, value=3, step=1
    )
    submitted = st.form_submit_button("Predict churn")

if submitted:
    row = pd.DataFrame([{
        "Age": age,
        "time_on_site_min": time_on_site,
        "past_purchases": past_purchases
    }])[features]

    prediction = int(model.predict(row)[0])
    if prediction == 1:
        st.error("Prediction: At risk of churning")
        st.write("The model assigned this customer the churned class (1).")
    else:
        st.success("Prediction: Not marked as churned")
        st.write("The model assigned this customer the non-churned class (0).")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(row)[0]
        st.caption("Model class probabilities")
        st.write({
            str(cls): f"{prob:.1%}"
            for cls, prob in zip(model.classes_, probabilities)
        })
