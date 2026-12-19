from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).with_name("credit_card_kmeans.joblib")
FEATURE_COLUMNS = [
    "Avg_Credit_Limit",
    "Total_Credit_Cards",
    "Total_visits_bank",
    "Total_visits_online",
    "Total_calls_made",
]
CLUSTER_PROFILES = {
    0: "Branch-oriented customers with moderate credit limits and card counts.",
    1: "High-credit, digitally engaged customers with many credit cards.",
    2: "Lower-credit customers with higher call-center usage.",
}


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Place credit_card_kmeans.joblib beside app.py."
        )
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Credit Card Customer Clustering", page_icon="💳")
st.title("Credit Card Customer Cluster")
st.write("Enter the customer's behavioral and credit features to predict their cluster.")

with st.form("customer_features"):
    avg_credit_limit = st.number_input(
        "Average credit limit",
        min_value=0,
        value=18000,
        step=1000,
    )
    total_credit_cards = st.number_input(
        "Total credit cards",
        min_value=1,
        value=5,
        step=1,
    )
    total_visits_bank = st.number_input(
        "Bank visits per year",
        min_value=0,
        value=2,
        step=1,
    )
    total_visits_online = st.number_input(
        "Online visits per year",
        min_value=0,
        value=2,
        step=1,
    )
    total_calls_made = st.number_input(
        "Calls made per year",
        min_value=0,
        value=3,
        step=1,
    )
    submitted = st.form_submit_button("Predict cluster", type="primary")

if submitted:
    customer = pd.DataFrame(
        [
            {
                "Avg_Credit_Limit": avg_credit_limit,
                "Total_Credit_Cards": total_credit_cards,
                "Total_visits_bank": total_visits_bank,
                "Total_visits_online": total_visits_online,
                "Total_calls_made": total_calls_made,
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    model = load_model()
    cluster = int(model.predict(customer)[0])
    st.success(f"This customer belongs to Cluster {cluster}.")
    st.caption(CLUSTER_PROFILES[cluster])
