# 🛡️ FraudGuard — Credit Card Fraud Detection

A machine-learning web app that scores a credit-card transaction for fraud
risk in real time. Enter the transaction details (amount, how it compares to
the customer's typical spend, time of day, merchant type, location signals)
and a Random Forest classifier returns a fraud probability, a risk level and
a verdict — with one-click demo presets for a normal purchase, an unusual
purchase and a classic fraud pattern.

**Live demo:** https://fraudguard-rho.vercel.app

## Model & measured performance

* **Algorithm:** `RandomForestClassifier` (150 trees, max depth 12),
  trained with `class_weight="balanced_subsample"` to handle the 2% fraud
  class imbalance.
* **Data:** 60,000 **synthetic** transactions generated in `train.py`
  (seed 42). No real cardholder data exists in this project — legitimate and
  fraudulent rows are drawn from two documented behavioural distributions
  (fraud = victim's card used far above its normal amount, at night, from
  abroad, online, in bursts, far from home). This is demo data, labelled as
  such everywhere.
* **Held-out test split (12,000 transactions, stratified):**

| Metric    | Score  |
|-----------|--------|
| Precision | 0.9336 |
| Recall    | 0.8792 |
| F1 score  | 0.9056 |
| ROC-AUC   | 0.9941 |
| Accuracy  | 0.9963 |

Confusion matrix: TN=11,745 · FP=15 · FN=29 · TP=211.
Full run output: [`training_log.txt`](training_log.txt).

## Tech stack

Python · Flask · scikit-learn · NumPy · joblib · vanilla HTML/CSS/JS.
Model bundle is 1.68 MB — sized for serverless.

## Run locally

```bash
pip install -r requirements.txt
python api/index.py          # http://localhost:5001
python train.py              # (optional) regenerate the model + log
```

## Deploy to Vercel

```bash
npm i -g vercel   # once
vercel deploy     # from this folder; vercel.json routes all traffic
                  # to the Flask function in api/index.py
```

## API

`POST /api/predict` — JSON body: `amount`, `avg_amount`, `hour`,
`merchant` (name or index), `is_online`, `foreign`, `dist_km`, `txns_24h`.
Returns `fraud_probability`, `risk_level`, `verdict`, `amount_ratio`.

---

**Author:** Ali Hassan Hashmi — BSAI student at Superior University,
Python/AI developer, Founder of Hashmi Digital.
