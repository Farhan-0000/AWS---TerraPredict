import os
from datetime import datetime, timezone
from decimal import Decimal
import time
import boto3
from dotenv import load_dotenv
import os

load_dotenv("secrets.env")

aws_key = os.getenv("AWS_ACCESS_KEY_ID")
aws_secret = os.getenv("AWS_SECRET_ACCESS_KEY")
aws_region = os.getenv("AWS_REGION")

dynamodb = boto3.resource('dynamodb', aws_access_key_id=aws_key, aws_secret_access_key=aws_secret, region_name=aws_region)
table = dynamodb.Table('FarmerFieldData')
s3 = boto3.client('s3', aws_access_key_id=aws_key, aws_secret_access_key=aws_secret, region_name=aws_region)

bucket_name = 'crop-yield-data-23bai1160'  
model_key = 'final_yield_model.joblib'
scaler_key = 'scaler_y.joblib'
csv_key = 'final_df.csv'

local_model_path = 'final_yield_model.joblib'
local_scaler_path = 'scaler_y.joblib'
local_csv_path = 'final_df.csv'

s3.download_file(bucket_name, model_key, local_model_path)
s3.download_file(bucket_name, scaler_key, local_scaler_path)
s3.download_file(bucket_name, csv_key, local_csv_path)


import requests
import json
import numpy as np
import pandas as pd
import joblib
from googletrans import Translator
import os
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
crop_mapping = {
    'arecanut': 0, 'arhar/tur': 1, 'bajra': 2, 'banana': 3, 'barley': 4, 'black pepper': 5,
    'cardamom': 6, 'cashewnut': 7, 'castor seed': 8, 'coconut': 9, 'coriander': 10,
    'cotton': 11, 'cowpea': 12, 'dry chillies': 13, 'garlic': 14, 'ginger': 15,
    'gram': 16, 'groundnut': 17, 'guar seed': 18, 'horse-gram': 19, 'jowar': 20,
    'jute': 21, 'khesari': 22, 'linseed': 23, 'maize': 24, 'masoor': 25, 'mesta': 26,
    'moong': 27, 'moth': 28, 'niger seed': 29, 'oilseeds total': 30, 'onion': 31,
    'other  rabi pulses': 32, 'other cereals': 33, 'other kharif pulses': 34,
    'other oilseeds': 35, 'other summer pulses': 36, 'peas & beans ': 37, 'potato': 38,
    'ragi': 39, 'rapeseed &mustard': 40, 'rice': 41, 'safflower': 42, 'sannhamp': 43,
    'sesamum': 44, 'small millets': 45, 'soyabean': 46, 'sugarcane': 47, 'sunflower': 48,
    'sweet potato': 49, 'tapioca': 50, 'tobacco': 51, 'turmeric': 52, 'urad': 53, 'wheat': 54
}
model = joblib.load(local_model_path)
scaler_y = joblib.load(local_scaler_path)
df = pd.read_csv(local_csv_path)


def extract_features_openrouter(user_input):
    prompt = f'''
Provide ONLY this JSON with keys Humidity, Production, Area, Pesticide, Fertilizer, Crop (lowercase string)
Please provide strictly valid JSON. Make sure all strings are enclosed in double quotes and all curly braces are closed.
:

{{
"Humidity": number,
"Production": number,
"Area": number,
"Pesticide": number,
"Fertilizer": number,
"Crop": "string"
}}

Input: "{user_input}"
'''
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": "openai/gpt-5",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 600,
        "extra_body": {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "type": "object",
                    "properties": {
                        "Humidity": {"type": "number"},
                        "Production": {"type": "number"},
                        "Area": {"type": "number"},
                        "Pesticide": {"type": "number"},
                        "Fertilizer": {"type": "number"},
                        "Crop": {"type": "string"}
                    },
                    "required": ["Humidity", "Production", "Area", "Pesticide", "Fertilizer", "Crop"]
                }
            }
        }
    }
    for attempt in range(3):
        response = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=data)
        response_json = response.json()
        if 'choices' not in response_json:
            print(f"API returned error or unexpected response: {response_json}")
            continue
        generated_text = response_json['choices'][0]['message'].get('content', '').strip()
        print(f"Attempt {attempt + 1} raw output:\n{generated_text}\n")
        if generated_text:
            try:
                features = json.loads(generated_text)
                return features
            except json.JSONDecodeError as e:
                print(f"JSON decode error: {e}")
        else:
            print("Empty output, retrying...")
    raise ValueError("Failed to get valid JSON features after 3 retries.")

def append_to_csv(features, predicted_yield, filename='final_df.csv'):
    row_data = {
        'Humidity': float(features['Humidity']),
        'Production': float(features['Production']),
        'Area': float(features['Area']),
        'Pesticide': float(features['Pesticide']),
        'Fertilizer': float(features['Fertilizer']),
        'Crop': crop_mapping.get(features['Crop']),
        'Yield': predicted_yield
    }
    new_row = pd.DataFrame([row_data])
    if os.path.exists(filename):
        new_row.to_csv(filename, mode='a', header=False, index=False)
    else:
        new_row.to_csv(filename, mode='w', header=True, index=False)

def validate_and_fill_features(features):
    defaults = {
        "Humidity": 50.0,
        "Production": 1000.0,
        "Area": 1500.0,
        "Pesticide": 1000.0,
        "Fertilizer": 5000,
        "Crop": "wheat"
    }
    for key in defaults:
        val = features.get(key)
        if val in [None, "", 0, "unknown", "Unknown", "UNKNOWN"]:
            features[key] = defaults[key]
    crop_val = features.get("Crop", "")
    crop_name = str(crop_val).lower() if crop_val is not None else ""
    if crop_name not in crop_mapping:
        print(f"Warning: Unknown crop '{crop_val}', defaulting to '{defaults['Crop']}'.")
        features["Crop"] = defaults["Crop"]
    else:
        features["Crop"] = crop_name
    return features

def predict_yield(features):
    features = validate_and_fill_features(features)
    crop_encoded = crop_mapping.get(features["Crop"])
    if crop_encoded is None:
        raise ValueError(f"Unknown crop '{features['Crop']}'.")
    X = pd.DataFrame([{
        'Humidity': float(features['Humidity']),
        'Production': float(features['Production']),
        'Area': float(features['Area']),
        'Pesticide': float(features['Pesticide']),
        'Fertilizer': float(features['Fertilizer']),
        'Crop': crop_encoded
    }])
    y_scaled_pred = model.predict(X)
    y_pred = scaler_y.inverse_transform(y_scaled_pred.reshape(-1, 1))
    return y_pred[0, 0]

def translate_to_english(text):
    translator = Translator()
    translated = translator.translate(text, dest='en')
    return translated.text

class CropOptimizationProblem(ElementwiseProblem):
    def __init__(self, user_features):
        max_area = user_features['Area']
        super().__init__(
            n_var=3,
            n_obj=4,
            xl=np.array([500, 0, 0]),
            xu=np.array([max_area, 10000, 5000])
        )
        self.user_features = user_features
    def _evaluate(self, x, out, *args, **kwargs):
        area, fertilizer, pesticide = x
        features = self.user_features.copy()
        features['Area'] = area
        features['Fertilizer'] = fertilizer
        features['Pesticide'] = pesticide
        yield_pred = predict_yield(features)
        out["F"] = [-yield_pred, area, fertilizer, pesticide]

def log_prediction_to_dynamodb(features, predicted_yield):
    prediction_id = int(time.time() * 1000)
    timestamp = datetime.now(timezone.utc).isoformat()
    item = {
        'PredictionID': prediction_id,
        'Timestamp': timestamp,
        'Humidity': Decimal(str(features['Humidity'])),
        'Pesticide': Decimal(str(features['Pesticide'])),
        'Fertilizer': Decimal(str(features['Fertilizer'])),
        'Land': Decimal(str(features['Area'])), 
        'Production': Decimal(str(features['Production'])),
        'Yield': Decimal(str(predicted_yield))
    }
    table.put_item(Item=item)
    print(f"Logged prediction {prediction_id} to DynamoDB")

def optimize_inputs(user_features):
    problem = CropOptimizationProblem(user_features)
    algorithm = NSGA2(pop_size=50)
    res = minimize(problem, algorithm, ('n_gen', 20), verbose=True)
    print("\nPareto optimal solutions:")
    for i, solution in enumerate(res.X):
        print(f"Solution {i}: Area={solution[0]:.1f}, Fertilizer={solution[1]:.1f}, "
              f"Pesticide={solution[2]:.1f}, Objectives={res.F[i]}")
    yields = [-obj[0] for obj in res.F]
    idx_best = np.argmax(yields)
    opt_yield = yields[idx_best]
    best_sol = res.X[idx_best]
    area_opt, fert_opt, pest_opt = best_sol
    base_yield = predict_yield(user_features)
    percent_improvement = ((opt_yield - base_yield) / base_yield) * 100
    recommendation = (
        f"To improve your yield by {percent_improvement:.1f}%, "
        f"use {area_opt:.1f} acres of land, {fert_opt:.1f} units of fertilizer, "
        f"and {pest_opt:.1f} units of pesticide."
    )
    return res, recommendation

def main():
    user_text = input("Describe your crop scenario: ")
    translated_text = translate_to_english(user_text)
    print("Translated Input:", translated_text)
    try:
        features = extract_features_openrouter(translated_text)
        user_features = validate_and_fill_features(features)
        predicted_yield = predict_yield(features)
        print(f"Predicted Yield: {predicted_yield:.2f} metric tonnes per unit area")
        append_to_csv(features, predicted_yield, filename=local_csv_path)
        print("\nNew data appended to CSV!")
        log_prediction_to_dynamodb(features, predicted_yield)
        print("\nRunning optimization to improve inputs...")
        res, recommendation = optimize_inputs(user_features)
        print("Recommendation for farmer:")
        print(recommendation)

    except Exception as e:
        print("Error:", e)
