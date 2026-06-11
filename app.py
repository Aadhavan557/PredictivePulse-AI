import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "predictive_maintenance_model.pkl"
ARTIFACTS_PATH = BASE_DIR / "model_artifacts.pkl"
PREPROCESS_PATH = BASE_DIR / "preprocessing_artifacts.pkl"

FEATURE_LABELS = {
    "Type": "Product type",
    "Air temperature": "Air temperature (K)",
    "Process temperature": "Process temperature (K)",
    "Rotational speed": "Rotational speed (rpm)",
    "Torque": "Torque (Nm)",
    "Tool wear": "Tool wear (min)",
}

DEFAULTS = {
    "Type": "M",
    "Air temperature": 300.0,
    "Process temperature": 310.0,
    "Rotational speed": 1500.0,
    "Torque": 40.0,
    "Tool wear": 100.0,
}


@st.cache_resource
def load_artifacts():
    if ARTIFACTS_PATH.exists():
        with open(ARTIFACTS_PATH, "rb") as f:
            bundle = pickle.load(f)
        return (
            bundle["model"],
            bundle["label_encoder"],
            bundle["scaler"],
            bundle["num_cols"],
            bundle["feature_columns"],
        )

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(PREPROCESS_PATH, "rb") as f:
        preprocess = pickle.load(f)

    return (
        model,
        preprocess["label_encoder"],
        preprocess["scaler"],
        preprocess["num_cols"],
        preprocess["feature_columns"],
    )


def preprocess_input(raw: dict, label_encoder, scaler, num_cols, feature_columns) -> pd.DataFrame:
    row = raw.copy()
    row["Type"] = label_encoder.transform([row["Type"]])[0]

    df = pd.DataFrame([row])
    df[num_cols] = scaler.transform(df[num_cols])
    return df[feature_columns]


def main():
    st.set_page_config(
        page_title="Predictive Maintenance",
        page_icon="⚙️",
        layout="wide",
    )

    st.title("Predictive Maintenance for Machines")
    st.markdown(
        "Enter machine sensor readings to predict whether a **machine failure** is likely. "
        "The model is a Random Forest trained on the [AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset."
    )

    try:
        model, label_encoder, scaler, num_cols, feature_columns = load_artifacts()
    except FileNotFoundError:
        st.error(
            "Model files not found. Run `python main.py` to train the model, "
            "or ensure `predictive_maintenance_model.pkl` and `preprocessing_artifacts.pkl` exist."
        )
        st.stop()

    col_form, col_info = st.columns([1.2, 1])

    with col_form:
        st.subheader("Machine readings")
        with st.form("prediction_form"):
            machine_type = st.selectbox(
                FEATURE_LABELS["Type"],
                options=list(label_encoder.classes_),
                index=list(label_encoder.classes_).index(DEFAULTS["Type"]),
            )
            air_temp = st.number_input(
                FEATURE_LABELS["Air temperature"],
                min_value=295.0,
                max_value=305.0,
                value=DEFAULTS["Air temperature"],
                step=0.1,
            )
            process_temp = st.number_input(
                FEATURE_LABELS["Process temperature"],
                min_value=305.0,
                max_value=314.0,
                value=DEFAULTS["Process temperature"],
                step=0.1,
            )
            rotational_speed = st.number_input(
                FEATURE_LABELS["Rotational speed"],
                min_value=1168,
                max_value=2886,
                value=int(DEFAULTS["Rotational speed"]),
                step=1,
            )
            torque = st.number_input(
                FEATURE_LABELS["Torque"],
                min_value=3.8,
                max_value=76.6,
                value=DEFAULTS["Torque"],
                step=0.1,
            )
            tool_wear = st.number_input(
                FEATURE_LABELS["Tool wear"],
                min_value=0.0,
                max_value=253.0,
                value=DEFAULTS["Tool wear"],
                step=1.0,
            )

            submitted = st.form_submit_button("Predict failure risk", type="primary", use_container_width=True)

    with col_info:
        st.subheader("About the model")
        st.markdown(
            """
            **Inputs**
            - Product type: L (low), M (medium), H (high) variant
            - Environmental and process temperatures (Kelvin)
            - Rotational speed, torque, and tool wear

            **Output**
            - `No failure` — machine is expected to operate normally
            - `Failure likely` — schedule inspection or maintenance
            """
        )

        if hasattr(model, "feature_importances_"):
            importance = pd.DataFrame(
                {
                    "Feature": [FEATURE_LABELS.get(c, c) for c in feature_columns],
                    "Importance": model.feature_importances_,
                }
            ).sort_values("Importance", ascending=True)

            st.markdown("**Feature importance**")
            st.bar_chart(importance.set_index("Feature"))

    if submitted:
        raw = {
            "Type": machine_type,
            "Air temperature": air_temp,
            "Process temperature": process_temp,
            "Rotational speed": rotational_speed,
            "Torque": torque,
            "Tool wear": tool_wear,
        }

        features = preprocess_input(raw, label_encoder, scaler, num_cols, feature_columns)
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        failure_prob = float(probabilities[1]) if len(probabilities) > 1 else float(prediction)

        st.divider()
        st.subheader("Prediction result")

        if prediction == 1:
            st.error(f"Failure likely — estimated risk: **{failure_prob:.1%}**")
            st.warning("Consider scheduling maintenance or a detailed inspection.")
        else:
            st.success(f"No failure expected — estimated risk: **{failure_prob:.1%}**")
            st.info("Machine readings are within normal operating expectations.")

        prob_df = pd.DataFrame(
            {
                "Outcome": ["No failure", "Failure likely"],
                "Probability": [
                    float(probabilities[0]),
                    float(probabilities[1]) if len(probabilities) > 1 else 0.0,
                ],
            }
        )
        st.bar_chart(prob_df.set_index("Outcome"))


if __name__ == "__main__":
    main()
