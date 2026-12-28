"""Dashboard.  Run: streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st

from src.business import Assumptions, compare_strategies, expected_gain
from src.train import MODEL_PATH, split, train

st.set_page_config(page_title="RetainIQ", layout="wide")
st.title("RetainIQ: who is worth retaining?")


@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        train()
    return joblib.load(MODEL_PATH)


model = get_model()
_, X_test, _, y_test = split()
prob = model.predict_proba(X_test)[:, 1]

st.sidebar.header("Business assumptions")
a = Assumptions(
    offer_cost=st.sidebar.slider("Offer cost ($)", 0, 300, 50),
    success_rate=st.sidebar.slider("Offer success rate", 0.0, 1.0, 0.30),
    margin=st.sidebar.slider("Gross margin", 0.0, 1.0, 0.70),
    horizon_months=st.sidebar.slider("Months retained", 1, 36, 12),
)

st.subheader("Campaign strategies (held-out customers)")
table = pd.DataFrame(compare_strategies(prob, y_test, X_test["MonthlyCharges"], a)).T
st.dataframe(table, width="stretch")
st.bar_chart(table["profit"])

st.subheader("Priority list")
ranked = X_test[["tenure", "Contract", "MonthlyCharges"]].assign(
    churn_probability=prob.round(3),
    expected_gain=expected_gain(prob, X_test["MonthlyCharges"], a).round(2),
).sort_values("expected_gain", ascending=False)
ranked = ranked[ranked["expected_gain"] > 0]
st.write(f"{len(ranked)} customers worth contacting")
st.dataframe(ranked, width="stretch")
st.download_button("Download CSV", ranked.to_csv(), "priority_list.csv", "text/csv")
