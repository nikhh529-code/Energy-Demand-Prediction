import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Energy Demand Predictor",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Energy Demand Prediction")
st.caption("Predict building energy consumption using your trained scikit-learn Pipeline.")

MODEL_PATH = "best_energy_demand_model.joblib"

# Load the saved scikit-learn Pipeline (preprocessor + model)
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"Model file `{MODEL_PATH}` not found in the current folder. "
        "Run your training script first so `best_energy_demand_model.joblib` is saved next to this app."
    )
    st.stop()

# Automatically detect whether the saved pipeline expects Hour / Month
expected_cols = list(getattr(model, "feature_names_in_", []))
uses_hour = "Hour" in expected_cols
uses_month = "Month" in expected_cols

tab_single, tab_batch = st.tabs(["Single Prediction", "Batch CSV Prediction"])

# ==============================================================================
# TAB 1: Single Building Record Prediction
# ==============================================================================
with tab_single:
    st.subheader("Enter Building & Environmental Conditions")

    col1, col2, col3 = st.columns(3)

    with col1:
        temperature = st.slider("Temperature (°C)", min_value=15.0, max_value=35.0, value=25.0, step=0.1)
        humidity = st.slider("Humidity (%)", min_value=20.0, max_value=80.0, value=45.0, step=0.5)
        square_footage = st.number_input(
            "Square Footage (sq ft)", min_value=500.0, max_value=5000.0, value=1500.0, step=50.0
        )

    with col2:
        occupancy = st.slider("Occupancy (People)", min_value=0, max_value=15, value=5, step=1)
        renewable_energy = st.slider("Renewable Energy", min_value=0.0, max_value=40.0, value=15.0, step=0.5)
        day_of_week = st.selectbox(
            "Day of Week",
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        )

    with col3:
        hvac_usage = st.radio("HVAC Usage", ["On", "Off"], horizontal=True)
        lighting_usage = st.radio("Lighting Usage", ["On", "Off"], horizontal=True)
        holiday = st.radio("Holiday", ["No", "Yes"], horizontal=True)

        if uses_hour:
            hour = st.slider("Hour of Day", min_value=0, max_value=23, value=12, step=1)
        if uses_month:
            month = st.slider("Month", min_value=1, max_value=12, value=1, step=1)

    if st.button("Predict Energy Consumption", type="primary"):
        row = {
            "Temperature": temperature,
            "Humidity": humidity,
            "SquareFootage": square_footage,
            "Occupancy": occupancy,
            "HVACUsage": hvac_usage,
            "LightingUsage": lighting_usage,
            "RenewableEnergy": renewable_energy,
            "DayOfWeek": day_of_week,
            "Holiday": holiday,
        }
        if uses_hour:
            row["Hour"] = hour
        if uses_month:
            row["Month"] = month

        input_df = pd.DataFrame([row])
        if expected_cols:
            input_df = input_df[expected_cols]

        prediction = float(model.predict(input_df)[0])

        # Reference demand bands based on Energy_consumption.csv quartiles (Q1=71.5, Q3=82.9)
        if prediction < 71.5:
            band = "Low Demand"
        elif prediction <= 82.9:
            band = "Moderate Demand"
        else:
            band = "High Demand"

        res_col1, res_col2 = st.columns(2)
        res_col1.metric("Predicted Energy Consumption", f"{prediction:.2f}")
        res_col2.metric("Demand Level", band)

        with st.expander("View Input Record Sent to Pipeline"):
            st.dataframe(input_df, use_container_width=True)


# ==============================================================================
# TAB 2: Batch Predictions from an Uploaded CSV
# ==============================================================================
with tab_batch:
    st.subheader("Upload a CSV File for Batch Predictions")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(batch_df):,}** rows.")

        features_df = batch_df.copy()

        # Extract Hour / Month from Timestamp if the saved pipeline expects them
        if "Timestamp" in features_df.columns:
            ts = pd.to_datetime(features_df["Timestamp"])
            if uses_hour and "Hour" not in features_df.columns:
                features_df["Hour"] = ts.dt.hour
            if uses_month and "Month" not in features_df.columns:
                features_df["Month"] = ts.dt.month
            features_df = features_df.drop(columns=["Timestamp"])

        if "EnergyConsumption" in features_df.columns:
            features_df = features_df.drop(columns=["EnergyConsumption"])

        missing = [c for c in expected_cols if c not in features_df.columns]
        if missing:
            st.error(f"Uploaded CSV is missing required columns: {missing}")
        else:
            if expected_cols:
                features_df = features_df[expected_cols]

            preds = model.predict(features_df)
            output_df = batch_df.copy()
            output_df["Predicted_EnergyConsumption"] = preds.round(3)

            m1, m2, m3 = st.columns(3)
            m1.metric("Mean Predicted", f"{preds.mean():.2f}")
            m2.metric("Min Predicted", f"{preds.min():.2f}")
            m3.metric("Max Predicted", f"{preds.max():.2f}")

            st.dataframe(output_df.head(20), use_container_width=True)

            csv_bytes = output_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_bytes,
                file_name="energy_demand_predictions.csv",
                mime="text/csv",
            )