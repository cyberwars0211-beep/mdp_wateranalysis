import streamlit as st
st.write("✅ Streamlit is working")
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def generate_conclusion(prediction, confidence):
    if prediction == 1:
        return (
            f"The analyzed water sample is predicted to be potable with a confidence of "
            f"{confidence}%. The physicochemical parameters are within acceptable limits, "
            f"making the water suitable for human consumption."
        )
    else:
        return (
            f"The analyzed water sample is predicted to be non-potable with a confidence of "
            f"{confidence}%. Certain chemical parameters exceed safe thresholds, "
            f"and the water is not recommended for drinking without treatment."
        )


try:
    model = joblib.load("water_model.pkl")
    scaler = joblib.load("scaler.pkl")
    st.success("Model loaded successfully")
except Exception as e:
    st.error("Model loading failed")
    st.error(e)
    st.stop()


st.title("💧 AI Water Quality Prediction System")

features = [
    "pH", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic Carbon", "Trihalomethanes", "Turbidity"
]

inputs = []

for feature in features:
    value = st.number_input(feature)
    inputs.append(value)

if st.button("Analyze Water"):
    data = np.array(inputs).reshape(1, -1)
    data = scaler.transform(data)
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0]
    confidence = round(max(probability) * 100, 2)


    if prediction == 1:
        st.success(f"✅ Water is SAFE for drinking\n\nConfidence: {confidence}%")
    else:
        st.error(f"❌ Water is NOT SAFE for drinking\n\nConfidence: {confidence}%")


    st.subheader("🧾 AI-Generated Conclusion")
    st.write(generate_conclusion(prediction, confidence))


    st.subheader("📊 Feature Importance Analysis")

    importances = model.feature_importances_

    feature_df = pd.DataFrame({
        "Feature": features,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    st.bar_chart(feature_df.set_index("Feature"))

