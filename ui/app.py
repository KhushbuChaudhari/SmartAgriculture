import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np

# -------------------------
# Page setup
# -------------------------
st.set_page_config(page_title="Smart Agriculture Advisor", page_icon="🌾", layout="centered")
st.title("🌾 Smart Agriculture Crop Recommendation & Advisory System")
st.markdown("""
Welcome to the **Smart Agriculture Assistant** — powered by Machine Learning 🌱  
This system analyzes your soil and environment data, recommends the best crop,  
and provides **nutrient balance and cultivation guidance** for smarter decisions.
""")

# -------------------------
# Model Loading
# -------------------------
BASELINE_MODEL_PATH = os.path.join("models", "baseline_model.pkl")
OPTIMIZED_MODEL_PATH = os.path.join("models", "optimized_model.pkl")

model = None
model_type = ""
if os.path.exists(OPTIMIZED_MODEL_PATH):
    model = joblib.load(OPTIMIZED_MODEL_PATH)
    model_type = "Optimized Model (PSO/GA)"
elif os.path.exists(BASELINE_MODEL_PATH):
    model = joblib.load(BASELINE_MODEL_PATH)
    model_type = "Baseline Model"
else:
    st.error("❌ No trained model found! Please train a model first.")
    st.stop()

# -------------------------
# Input Section
# -------------------------
st.subheader("🧪 Enter Soil and Climate Parameters")
with st.form("crop_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        N = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=90.0)
        P = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=42.0)
        K = st.number_input("Potassium (K)", min_value=0.0, max_value=200.0, value=43.0)
    with col2:
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=20.88)
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0)
    with col3:
        ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=300.0, value=202.93)
    
    submitted = st.form_submit_button("🌱 Predict Crop")

# -------------------------
# Helper Functions
# -------------------------
def nutrient_report(N, P, K, ph):
    report = ""
    report += f"**Nitrogen (N):** {'✅ Optimal' if 50 <= N <= 120 else '⚠️ Low' if N < 50 else '🔺 High'}\n\n"
    report += f"**Phosphorus (P):** {'✅ Optimal' if 35 <= P <= 90 else '⚠️ Low' if P < 35 else '🔺 High'}\n\n"
    report += f"**Potassium (K):** {'✅ Optimal' if 30 <= K <= 80 else '⚠️ Low' if K < 30 else '🔺 High'}\n\n"
    report += f"**Soil pH:** {'✅ Neutral' if 6.0 <= ph <= 7.5 else '⚠️ Acidic' if ph < 6.0 else '⚠️ Alkaline'}\n\n"
    return report

CROP_DETAILS = {
    "rice": {
        "emoji": "🌾",
        "description": "Rice thrives in clayey, water-retentive soil with high humidity and rainfall.",
        "conditions": "Ideal temperature: 20–30°C | Requires standing water | pH 5.5–7.0",
        "advice": [
            "Maintain flooded conditions during early growth stages.",
            "Use organic manure to increase soil fertility.",
            "Avoid sandy soil as it drains water too quickly."
        ]
    },
    "maize": {
        "emoji": "🌽",
        "description": "Maize grows well in warm climates with moderate rainfall and well-drained loamy soil.",
        "conditions": "Ideal temperature: 18–27°C | Rainfall: 50–100mm | pH 5.8–7.0",
        "advice": [
            "Avoid waterlogging during germination.",
            "Apply nitrogen in split doses for better yield.",
            "Ensure good sunlight exposure."
        ]
    },
    "banana": {
        "emoji": "🍌",
        "description": "Banana requires warm temperatures, high humidity, and rich organic soil.",
        "conditions": "Ideal temperature: 25–35°C | pH 6.0–7.5 | Heavy rainfall or irrigation needed",
        "advice": [
            "Mulch around plants to retain moisture.",
            "Provide regular irrigation but avoid stagnant water.",
            "Use potassium-rich fertilizers for fruit quality."
        ]
    },
    "cotton": {
        "emoji": "🧺",
        "description": "Cotton grows in black or alluvial soil, preferring sunny and dry weather.",
        "conditions": "Temperature: 21–30°C | Low humidity | Moderate rainfall",
        "advice": [
            "Ensure good drainage to prevent root rot.",
            "Apply balanced NPK fertilizer during flowering.",
            "Control pests regularly to protect buds."
        ]
    },
}

# -------------------------
# Prediction
# -------------------------
if submitted:
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    try:
        prediction = model.predict(input_data)[0]
        if hasattr(model, "predict_proba"):
            confidence = np.max(model.predict_proba(input_data)) * 100
        else:
            confidence = None

        st.success(f"### {CROP_DETAILS.get(prediction, {}).get('emoji', '🌱')} Recommended Crop: **{prediction.upper()}**")
        if confidence:
            st.info(f"Model Confidence: **{confidence:.2f}%**")
        st.caption(f"Prediction made using **{model_type}**")

        st.markdown("---")
        st.subheader("🧪 Soil Nutrient Status Report")
        st.markdown(nutrient_report(N, P, K, ph))

        st.markdown("---")
        st.subheader("🌿 Detailed Crop Information")
        details = CROP_DETAILS.get(prediction.lower(), {})
        if details:
            st.write(f"**Description:** {details['description']}")
            st.write(f"**Ideal Conditions:** {details['conditions']}")
            st.markdown("**Farming Tips:**")
            for tip in details["advice"]:
                st.markdown(f"- {tip}")
        else:
            st.info("General advice: Maintain balanced soil fertility and sufficient irrigation.")

    except Exception as e:
        st.error(f"⚠️ Error making prediction: {e}")
