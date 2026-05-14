# TerraPredict 🌾

**AI-Powered Crop Yield Predictor**

TerraPredict is a full-stack precision agriculture platform that lets farmers describe their situation in plain language -- in any language -- and get back a data-driven yield prediction with actionable optimization recommendations. No forms, no dropdowns, no technical knowledge required.

---

## Overview

Most agricultural ML tools require structured numerical input: pH level, nitrogen content, rainfall in millimetres. Real farmers don't think in those terms. TerraPredict bridges this gap by using an LLM to extract structured agronomic features from a natural language description, running those features through a trained scikit-learn model, and then using scipy optimization to recommend input adjustments that would improve the predicted yield.

---

## How It Works

```
User types: "I'm growing rice in Tamil Nadu. Soil feels dry, used urea twice, 
             monsoon was weak this year, small plot about 2 acres."
                        |
                        v
         LLM (OpenRouter) extracts structured features:
         { crop: "rice", region: "Tamil Nadu", soil_moisture: "low",
           fertilizer: "urea", rainfall: "below average", area_ha: 0.8 }
                        |
                        v
         scikit-learn yield model predicts: 2.3 tonnes/ha
                        |
                        v
         scipy optimizer suggests: increase irrigation by ~20%,
                                   add potassium supplement
                        |
                        v
         Results displayed in Streamlit UI + logged to AWS DynamoDB
```

---

## Features

**Natural language input** -- describe your farm scenario conversationally, in any language. The LLM handles translation and feature extraction in a single step.

**LLM-driven feature extraction** -- OpenRouter (LLM API) parses unstructured text into the structured feature vector the ML model expects, removing the need for manual form entry.

**ML yield prediction** -- a trained scikit-learn regression model (Random Forest + gradient boosting ensemble) predicts crop yield based on extracted agronomic features.

**Input optimization** -- scipy's `minimize` function finds the input adjustments (fertilizer, irrigation, etc.) that would maximize predicted yield given practical constraints.

**Cloud persistence** -- every prediction and its input features are logged to AWS DynamoDB for longitudinal tracking and dataset growth.

**Streamlit interface** -- clean, fast web UI deployable locally or in the cloud.

---

## Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![AWS DynamoDB](https://img.shields.io/badge/AWS_DynamoDB-4053D6?style=flat-square&logo=amazondynamodb&logoColor=white)

---

## Repository Structure

```
TerraPredict/
├── app.py                    # Streamlit UI and main workflow
├── crop_backend.py           # LLM extraction, ML prediction, AWS logging
├── final_yield_model.joblib  # Trained scikit-learn model
├── scaler_y.joblib           # Target variable scaler
├── final_df.csv              # Training dataset
├── requirements.txt
└── secrets.env.example.txt   # Environment variable template
```

---

## Setup

```bash
git clone https://github.com/VijayFalcon/TerraPredict.git
cd TerraPredict
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

Configure your environment variables (OpenRouter API key, AWS credentials):
```bash
cp secrets.env.example.txt .env
# Fill in OPENROUTER_API_KEY and AWS credentials
aws configure   # or set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY in .env
```

Run:
```bash
python -m streamlit run app.py
```

---

## Future Work

- Add support for satellite imagery inputs (NDVI, soil moisture maps)
- Fine-tune a smaller LLM locally to remove the OpenRouter dependency
- Expand the dataset to cover more crops and regions across South Asia
- Add time-series yield tracking per farm over multiple seasons
