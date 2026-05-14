import streamlit as st
import pandas as pd
from crop_backend import (
    translate_to_english,
    extract_features_openrouter,
    validate_and_fill_features,
    predict_yield,
    append_to_csv,
    log_prediction_to_dynamodb,
    optimize_inputs,
)

# Streamlit UI setup
st.set_page_config(page_title="TerraPredict", layout="centered")
st.title("🌾 TerraPredict")
st.write("Describe your crop scenario below (any language):")

# Text input
user_text = st.text_area(
    "Your crop details:",
    placeholder="e.g. I have 2 acres of wheat with medium humidity and used 3000 fertilizer units",
    height=150,
)

# Predict button
if st.button("🔍 Predict Yield"):
    if not user_text.strip():
        st.warning("Please enter a crop description before predicting.")
    else:
        with st.spinner("Analyzing your input and predicting yield..."):
            try:
                # Step 1: Translate to English
                translated_text = translate_to_english(user_text)
                st.write("**Translated Input:**", translated_text)

                # Step 2: Extract features via OpenRouter
                features = extract_features_openrouter(translated_text)
                st.json(features)

                # Step 3: Validate and fill defaults
                user_features = validate_and_fill_features(features)

                # Step 4: Predict yield
                predicted_yield = predict_yield(user_features)
                st.success(f"🌾 Predicted Yield: **{predicted_yield:.2f} metric tonnes per unit area**")

                # Step 5: Save results
                append_to_csv(user_features, predicted_yield)
                log_prediction_to_dynamodb(user_features, predicted_yield)

                # Step 6: Optimization
                st.info("Running optimization to find better input values...")
                res, recommendation = optimize_inputs(user_features)
                st.success(recommendation)

                st.balloons()

            except Exception as e:
                st.error(f"❌ Error: {e}")
