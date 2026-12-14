import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

try:
    import shap
except ImportError:
    shap = None

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fraud_model.joblib"
META_PATH = BASE_DIR / "models" / "model_meta.json"

app = Flask(__name__)

FEATURES = [
    "amount", "hour", "day_of_week", "transaction_type",
    "merchant_category", "country", "device_risk_score",
    "ip_risk_score", "account_age_days", "transactions_last_24h",
]

# Category order must match train_model.py.
CATEGORIES = {
    "transaction_type": ["purchase", "transfer", "withdrawal", "deposit", "payment"],
    "merchant_category": ["retail", "food", "travel", "electronics", "online", "utilities"],
    "country": ["INDIA", "UNITED STATES", "UNITED KINGDOM", "CANADA", "AUSTRALIA", "SINGAPORE"],
}

model = None
meta = {}
explainer = None


def load_artifacts():
    global model, meta, explainer
    model, meta, explainer = None, {}, None

    if not MODEL_PATH.is_file():
        app.logger.warning("Model file not found: %s", MODEL_PATH)
        return

    try:
        model = joblib.load(MODEL_PATH)
    except Exception:
        app.logger.exception("Could not load trained model")
        return

    if META_PATH.is_file():
        try:
            with META_PATH.open("r", encoding="utf-8") as file:
                meta = json.load(file)
        except (OSError, json.JSONDecodeError):
            app.logger.exception("Could not read model metadata")

    if model is not None and shap is not None:
        try:
            explainer = shap.TreeExplainer(model)
        except Exception:
            app.logger.warning("SHAP explainer could not be initialized", exc_info=True)


def encode_transaction(data):
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")

    missing = [field for field in FEATURES if field not in data]
    if missing:
        raise ValueError("Missing required fields: " + ", ".join(missing))

    try:
        amount = float(data["amount"])
        hour = int(data["hour"])
        day = int(data["day_of_week"])
        device_risk = float(data["device_risk_score"])
        ip_risk = float(data["ip_risk_score"])
        account_age = int(data["account_age_days"])
        transaction_count = int(data["transactions_last_24h"])
    except (TypeError, ValueError):
        raise ValueError("One or more numeric fields contain invalid values.") from None

    if not all(np.isfinite(v) for v in [amount, device_risk, ip_risk]):
        raise ValueError("Numeric values must be finite.")
    if amount <= 0:
        raise ValueError("Transaction amount must be greater than zero.")
    if not 0 <= hour <= 23:
        raise ValueError("hour must be between 0 and 23.")
    if not 0 <= day <= 6:
        raise ValueError("day_of_week must be between 0 and 6.")
    if not 0 <= device_risk <= 1 or not 0 <= ip_risk <= 1:
        raise ValueError("Risk scores must be between 0 and 1.")
    if account_age < 1:
        raise ValueError("Account age must be at least one day.")

    if transaction_count < 0:
        raise ValueError("Transaction count cannot be negative.")

    row = {"amount": amount, "hour": hour, "day_of_week": day}
    for field in ("transaction_type", "merchant_category", "country"):
        value = str(data[field]).strip()
        choices = CATEGORIES[field]
        if field == "country":
            value = value.upper()
            normalized = [item.upper() for item in choices]
        else:
            value = value.lower()
            normalized = [item.lower() for item in choices]
        if value not in normalized:
            raise ValueError(f"Invalid {field}. Allowed values: {', '.join(choices)}")
        row[field] = normalized.index(value)

    row.update({
        "device_risk_score": device_risk,
        "ip_risk_score": ip_risk,
        "account_age_days": account_age,
        "transactions_last_24h": transaction_count,
    })
    return pd.DataFrame([row], columns=FEATURES)



def rule_based_reasons(data):
    reasons = []

    device_score = float(data["device_risk_score"])
    ip_score = float(data["ip_risk_score"])

    if device_score >= 0.70:
        reasons.append((
            "Device familiarity requires additional verification (simulated indicator).",
            "high"
        ))

    elif device_score >= 0.55:
        reasons.append((
            "A shared or unfamiliar device was selected (simulated indicator).",
            "medium"
        ))

    if ip_score >= 0.70:
        reasons.append((
            "The selected network type requires additional review (simulated indicator).",
            "high"
        ))

    elif ip_score >= 0.55:
        reasons.append((
            "Public Wi-Fi or VPN was selected (simulated indicator).",
            "medium"
        ))

    if float(data["amount"]) >= 5000:
        reasons.append((
            "Transaction amount is relatively high.",
            "medium"
        ))

    if int(data["transactions_last_24h"]) >= 15:
        reasons.append((
            "Transaction frequency is unusually high.",
            "high"
        ))

    if int(data["hour"]) <= 4:
        reasons.append((
            "Transaction occurred during a late-night period.",
            "medium"
        ))

    if int(data["account_age_days"]) <= 30:
        reasons.append((
            "The bank account is relatively new.",
            "medium"
        ))

    if str(data["merchant_category"]).lower() in ("online", "electronics"):
        reasons.append((
            "This merchant category has elevated exposure in the demo dataset.",
            "low"
        ))

    if str(data["transaction_type"]).lower() in ("transfer", "withdrawal"):
        reasons.append((
            "This transaction type has elevated exposure in the demo dataset.",
            "low"
        ))

    return reasons



def shap_explanation(X):
    if explainer is None:
        return []
    try:
        values = explainer.shap_values(X)
        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[0, :, -1]
        elif values.ndim == 2:
            values = values[0]
        if values.size != len(FEATURES):
            return []
        pairs = sorted(zip(FEATURES, values.astype(float)),
                       key=lambda item: abs(item[1]), reverse=True)
        return [{
            "feature": name.replace("_", " ").title(),
            "contribution": round(float(value), 4),
            "direction": "increases fraud risk" if value > 0 else "reduces fraud risk",
        } for name, value in pairs[:5]]
    except Exception:
        app.logger.warning("SHAP calculation failed", exc_info=True)
        return []


load_artifacts()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online" if model is not None else "model_missing",
        "model_loaded": model is not None,
        "model_name": meta.get("model_name", "Unavailable"),
        "threshold": float(meta.get("threshold", 0.5)),
    })



@app.route("/api/stats", methods=["GET"])
def stats():
    training_rows = int(meta.get("training_rows", 0))
    validation_rows = int(meta.get("validation_rows", 0))
    test_rows = int(meta.get("test_rows", 0))

    dataset_rows = (
        training_rows + validation_rows + test_rows
    )

    metrics = meta.copy()
    metrics["dataset_rows"] = dataset_rows

    return jsonify({
        "model_loaded": model is not None,
        "metrics": metrics
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({
            "error": "Model is not available. Run `python train_model.py` from your project folder, then restart Flask."
        }), 503

    try:
        data = request.get_json(silent=True)
        if data is None:
            return jsonify({"error": "Please send a valid JSON request body."}), 400

        X = encode_transaction(data)
        started = time.perf_counter()
        probability = float(model.predict_proba(X)[0][1])
        latency_ms = (time.perf_counter() - started) * 1000
        threshold = float(meta.get("threshold", 0.5))

        return jsonify({
            "fraud": bool(probability >= threshold),
            "probability": round(probability, 6),
            "risk_percentage": round(probability * 100, 2),
            "threshold": threshold,
            "latency_ms": round(latency_ms, 2),
            "reasons": [
                {"text": reason, "severity": severity}
                for reason, severity in rule_based_reasons(data)
            ],
            "shap": shap_explanation(X),
        })
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Check the Flask terminal for details."}), 500


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)