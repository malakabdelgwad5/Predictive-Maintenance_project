import streamlit as st
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

# ================= Load Model =================
model = joblib.load("xgboost_model.pkl")
scaler = joblib.load("robustscaler.pkl")

st.set_page_config(page_title="Predictive Maintenance", layout="wide")

st.title("🔧 Predictive Maintenance Dashboard")
st.write("Machine Failure Prediction using XGBoost 🚀")

# ================= Sidebar =================
st.sidebar.header("⚙️ Options")

mode = st.sidebar.radio(
    "Choose Mode:",
    ["Single Prediction", "Batch Prediction (CSV)", "Feature Importance"]
)

# =========================================================
# ============== 1. SINGLE PREDICTION ======================
# =========================================================
if mode == "Single Prediction":

    st.header("🧾 Enter Machine Data")

    Air_temperature_K = st.number_input("Air Temperature (K)")
    Process_temperature_K = st.number_input("Process Temperature (K)")
    Rotational_speed_rpm = st.number_input("Rotational Speed (rpm)")
    Torque_Nm = st.number_input("Torque (Nm)")
    Tool_wear_min = st.number_input("Tool Wear (min)")

    Type_L = st.selectbox("Type L", [0, 1])
    Type_M = st.selectbox("Type M", [0, 1])

    if st.button("Predict"):

        input_data = np.array([[
            Air_temperature_K,
            Process_temperature_K,
            Rotational_speed_rpm,
            Torque_Nm,
            Tool_wear_min,
            Type_L,
            Type_M
        ]])

        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)
        proba = model.predict_proba(input_scaled)[0][1]  # احتمال الفشل

        st.subheader("📊 Result")

        st.write(f"🔢 Failure Probability: **{proba*100:.2f}%**")

        if prediction[0] == 1:
            st.error("⚠️ Machine is likely to FAIL")
        else:
            st.success("✅ Machine is Healthy")

# =========================================================
# ============== 2. BATCH PREDICTION ======================
# =========================================================
elif mode == "Batch Prediction (CSV)":

    st.header("📂 Upload CSV File")

    file = st.file_uploader("Upload your CSV", type=["csv"])

    if file is not None:
        df = pd.read_csv(file)

        st.write("📊 Input Data Preview:")
        st.dataframe(df.head())

       
        features = [
            "Air_temperature_K",
            "Process_temperature_K",
            "Rotational_speed_rpm",
            "Torque_Nm",
            "Tool_wear_min",
            "Type_L",
            "Type_M"
        ]

        X = df[features]
        X_scaled = scaler.transform(X)

        preds = model.predict(X_scaled)
        probs = model.predict_proba(X_scaled)[:, 1]

        df["Prediction"] = preds
        df["Failure_Probability"] = probs

        st.write("📊 Results:")
        st.dataframe(df)

        st.download_button(
            "⬇️ Download Results",
            df.to_csv(index=False),
            file_name="predictions.csv"
        )

# =========================================================
# ============== 3. FEATURE IMPORTANCE ====================
# =========================================================
elif mode == "Feature Importance":

    st.header("📌 Feature Importance (XGBoost)")

    importance = model.feature_importances_

    features = [
        "Air_temperature_K",
        "Process_temperature_K",
        "Rotational_speed_rpm",
        "Torque_Nm",
        "Tool_wear_min",
        "Type_L",
        "Type_M"
    ]

    imp_df = pd.DataFrame({
        "Feature": features,
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)

    st.bar_chart(imp_df.set_index("Feature"))

    st.dataframe(imp_df)