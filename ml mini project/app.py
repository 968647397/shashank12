import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Attrition Dashboard", layout="wide")

# ---------------- LOAD ----------------
model = joblib.load("model.pkl")

# ---------------- HEADER ----------------
st.title("Employee Attrition Prediction System")

# ---------------- TABS ----------------
tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction (CSV)"])

# =====================================================
# 🔹 TAB 1 — SINGLE PREDICTION
# =====================================================
with tab1:

    st.subheader("Enter Employee Details")

    age = st.number_input("Age", 18, 60)
    income = st.number_input("Monthly Income")
    years = st.number_input("Years at Company")
    job_sat = st.slider("Job Satisfaction", 1, 5)
    work_bal = st.slider("Work Life Balance", 1, 5)
    overtime = st.selectbox("Overtime", ["No","Yes"])
    distance = st.number_input("Distance From Home")

    overtime_val = 1 if overtime == "Yes" else 0

    if st.button("Predict Attrition"):

        data = np.array([[age,income,years,job_sat,work_bal,overtime_val,distance]])

        pred = model.predict(data)
        prob = model.predict_proba(data)[0][1]*100

        if pred[0] == 1:
            st.error(f"LIKELY TO LEAVE ({round(prob,2)}%)")
        else:
            st.success(f"LIKELY TO STAY ({round(prob,2)}%)")

        # Gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob,
            title={'text': "Attrition Probability"},
            gauge={'axis': {'range': [0,100]}}
        ))
        st.plotly_chart(fig)

# =====================================================
# 🔹 TAB 2 — BATCH CSV PREDICTION
# =====================================================
with tab2:

    st.subheader("Upload CSV for Bulk Prediction")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        # -------- BEFORE --------
        st.subheader("📂 Preview of Uploaded Data (Before Prediction)")
        st.dataframe(df)

        # Convert Overtime
        if "OverTime" in df.columns:
            df["OverTime"] = df["OverTime"].map({"Yes":1, "No":0})

        required_cols = ['Age','MonthlyIncome','YearsAtCompany',
                         'JobSatisfaction','WorkLifeBalance',
                         'OverTime','DistanceFromHome']

        if all(col in df.columns for col in required_cols):

            X = df[required_cols]

            preds = model.predict(X)
            probs = model.predict_proba(X)[:,1]*100

            # -------- AFTER --------
            result_df = df.copy()
            result_df["Prediction"] = ["Leave" if p==1 else "Stay" for p in preds]
            result_df["Probability (%)"] = probs.round(2)

            st.subheader("📊 Prediction Results (After Prediction)")
            st.dataframe(result_df)

            # Download
            csv = result_df.to_csv(index=False).encode('utf-8')

            st.download_button(
                "Download Results CSV",
                csv,
                "attrition_results.csv",
                "text/csv"
            )

        else:
            st.error("CSV missing required columns")