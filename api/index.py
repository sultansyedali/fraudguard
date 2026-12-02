"""FraudGuard - Flask app (Vercel serverless entry point)."""
import os
import joblib
import numpy as np
from flask import Flask, request, jsonify, send_from_directory

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE = joblib.load(os.path.join(BASE, "model", "model.pkl"))
MODEL = BUNDLE["model"]
MERCHANTS = BUNDLE["merchants"]
THRESHOLD = BUNDLE.get("threshold", 0.5)

app = Flask(__name__)


@app.route("/")
def home():
    return send_from_directory(os.path.join(BASE, "public"), "index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": "RandomForestClassifier",
                    "merchants": MERCHANTS})


@app.route("/api/predict", methods=["POST"])
def predict():
    d = request.get_json(force=True)
    amount = float(d["amount"])
    avg_amount = float(d.get("avg_amount") or 60.0)
    ratio = amount / avg_amount if avg_amount > 0 else amount / 60.0
    merchant = d.get("merchant", 4)
    if isinstance(merchant, str):
        merchant = MERCHANTS.index(merchant) if merchant in MERCHANTS else 4
    x = np.array([[amount, ratio, avg_amount, float(d.get("hour", 14)),
                   int(merchant), int(bool(d.get("is_online", False))),
                   int(bool(d.get("foreign", False))),
                   float(d.get("dist_km", 2.0)),
                   float(d.get("txns_24h", 3))]])
    p = float(MODEL.predict_proba(x)[0, 1])
    if p >= 0.7:
        level, verdict = "HIGH", "Likely Fraud - block & review"
    elif p >= THRESHOLD:
        level, verdict = "MEDIUM", "Suspicious - manual review"
    elif p >= 0.25:
        level, verdict = "LOW-MEDIUM", "Probably legitimate - monitor"
    else:
        level, verdict = "LOW", "Legitimate"
    return jsonify({
        "fraud_probability": round(p, 4),
        "fraud_percent": round(p * 100, 1),
        "risk_level": level,
        "verdict": verdict,
        "is_fraud": bool(p >= THRESHOLD),
        "amount_ratio": round(ratio, 2),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
