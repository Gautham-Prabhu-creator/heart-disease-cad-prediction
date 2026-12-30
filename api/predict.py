import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parents[1] / "svm_model.pkl"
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


class handler(BaseHTTPRequestHandler):
    def _headers(self, status, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.end_headers()

    def _send_json(self, status, payload):
        self._headers(status)
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def do_OPTIONS(self):
        self._headers(204)

    def do_GET(self):
        self._send_json(405, {"error": "Method not allowed"})

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(content_length).decode("utf-8") or "{}")

            missing = [column for column in FEATURE_COLUMNS if column not in payload]
            if missing:
                self._send_json(
                    400,
                    {"error": f"Missing fields: {', '.join(missing)}"},
                )
                return

            age = payload["age"]
            if not isinstance(age, (int, float)) or age < 1 or age > 120:
                self._send_json(400, {"error": "Age must be between 1 and 120."})
                return

            ordered_payload = {column: payload[column] for column in FEATURE_COLUMNS}
            ordered_payload["fbs"] = (
                "True" if str(ordered_payload["fbs"]).lower() == "true" else "False"
            )
            ordered_payload["exang"] = (
                "True" if str(ordered_payload["exang"]).lower() == "true" else "False"
            )

            input_frame = pd.DataFrame([ordered_payload], columns=FEATURE_COLUMNS)
            model = joblib.load(MODEL_PATH)
            prediction = int(model.predict(input_frame)[0])

            self._send_json(
                200,
                {
                    "prediction": prediction,
                    "classification": "CAD" if prediction == 1 else "No CAD",
                },
            )
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})
