import json
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parents[2] / "svm_model.pkl"
FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalch",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


def handler(event, context):
    if event.get("httpMethod") == "OPTIONS":
        return {
            "statusCode": 204,
            "headers": {
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "Content-Type",
                "Access-Control-Allow-Methods": "POST, OPTIONS",
            },
            "body": "",
        }

    if event.get("httpMethod") != "POST":
        return {"statusCode": 405, "body": json.dumps({"error": "Method not allowed"})}

    try:
        payload = json.loads(event.get("body") or "{}")
        missing = [column for column in FEATURE_COLUMNS if column not in payload]
        if missing:
            return {
                "statusCode": 400,
                "body": json.dumps({"error": f"Missing fields: {', '.join(missing)}"}),
            }

        age = payload["age"]
        if not isinstance(age, (int, float)) or age < 1 or age > 120:
            return {
                "statusCode": 400,
                "body": json.dumps({"error": "Age must be between 1 and 120."}),
            }

        ordered_payload = {column: payload[column] for column in FEATURE_COLUMNS}
        ordered_payload["fbs"] = "True" if str(ordered_payload["fbs"]).lower() == "true" else "False"
        ordered_payload["exang"] = "True" if str(ordered_payload["exang"]).lower() == "true" else "False"
        input_frame = pd.DataFrame([ordered_payload], columns=FEATURE_COLUMNS)
        model = joblib.load(MODEL_PATH)
        prediction = int(model.predict(input_frame)[0])

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(
                {
                    "prediction": prediction,
                    "classification": "CAD" if prediction == 1 else "No CAD",
                }
            ),
        }
    except Exception as exc:
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": str(exc)}),
        }
