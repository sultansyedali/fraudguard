"""
FraudGuard - training script
Generates a realistic SYNTHETIC credit-card transaction dataset (documented,
labelled demo data - no real transactions). Legitimate and fraudulent
transactions are drawn from two documented behavioural distributions
(fraud = victim's card used at unusual amounts, at night, from abroad,
online, in bursts, far from home). Trains a RandomForest classifier with
class-imbalance handling and evaluates it on a held-out test split.

Run:  python train.py   (writes model/model.pkl + training_log.txt)
"""
import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, accuracy_score)

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(42)

MERCHANTS = ["Grocery", "Fuel", "Restaurant", "Retail Store", "Online Shopping",
             "Travel", "Pharmacy", "Entertainment"]

# ---------------------------------------------------------------- dataset ---
N_FRAUD = 1_200                      # ~2% of all transactions
N_LEGIT = 58_800
N = N_FRAUD + N_LEGIT


def legit_rows(n):
    avg = rng.lognormal(np.log(60), 0.7, n)
    ratio = rng.lognormal(0.0, 0.7, n)
    night = rng.random(n) < 0.15
    hour = np.where(night, rng.integers(0, 6, n), rng.integers(6, 24, n))
    merchant = rng.choice(8, n, p=[.22, .10, .14, .18, .20, .05, .06, .05])
    return dict(
        amount=np.clip(avg * ratio, 1, 20_000), amount_ratio=ratio, avg_amount=avg,
        hour=hour, merchant=merchant,
        is_online=(rng.random(n) < 0.35).astype(int),
        foreign=(rng.random(n) < 0.03).astype(int),
        dist_km=rng.exponential(8.0, n), txns_24h=rng.poisson(3.0, n))


def fraud_rows(n):
    avg = rng.lognormal(np.log(60), 0.7, n)          # victim's own baseline
    ratio = rng.lognormal(np.log(5.0), 0.9, n)       # far above the norm
    night = rng.random(n) < 0.60
    hour = np.where(night, rng.integers(0, 6, n), rng.integers(6, 24, n))
    merchant = rng.choice(8, n, p=[.02, .01, .02, .15, .45, .20, .02, .13])
    return dict(
        amount=np.clip(avg * ratio, 1, 20_000), amount_ratio=ratio, avg_amount=avg,
        hour=hour, merchant=merchant,
        is_online=(rng.random(n) < 0.80).astype(int),
        foreign=(rng.random(n) < 0.35).astype(int),
        dist_km=rng.exponential(60.0, n), txns_24h=rng.poisson(9.0, n))


L, F = legit_rows(N_LEGIT), fraud_rows(N_FRAUD)
FEATURES = ["amount", "amount_ratio", "avg_amount", "hour", "merchant",
            "is_online", "foreign", "dist_km", "txns_24h"]
X = np.column_stack([np.concatenate([L[k], F[k]]) for k in FEATURES])
y = np.concatenate([np.zeros(N_LEGIT, int), np.ones(N_FRAUD, int)])
perm = rng.permutation(N)
X, y = X[perm], y[perm]

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

# ------------------------------------------------------------------ model ---
clf = RandomForestClassifier(
    n_estimators=150, max_depth=12, min_samples_leaf=2,
    class_weight="balanced_subsample", n_jobs=-1, random_state=42)
clf.fit(X_tr, y_tr)

proba = clf.predict_proba(X_te)[:, 1]
pred = (proba >= 0.5).astype(int)
prec = precision_score(y_te, pred)
rec = recall_score(y_te, pred)
f1 = f1_score(y_te, pred)
auc = roc_auc_score(y_te, proba)
acc = accuracy_score(y_te, pred)
cm = confusion_matrix(y_te, pred)

os.makedirs(os.path.join(HERE, "model"), exist_ok=True)
bundle = {"model": clf, "features": FEATURES, "merchants": MERCHANTS,
          "threshold": 0.5}
out = os.path.join(HERE, "model", "model.pkl")
joblib.dump(bundle, out, compress=3)
size_mb = os.path.getsize(out) / 1e6

log = f"""FraudGuard training log
=======================
Dataset      : SYNTHETIC transactions generated in train.py (seed=42).
               No real cardholder data. Legit and fraud rows are drawn
               from two documented behavioural distributions (see
               train.py docstring) - demo data for portfolio purposes.
Rows         : {N}  (train {len(y_tr)}, test {len(y_te)}, stratified 80/20)
Fraud rate   : {y.mean()*100:.2f}%  (train {y_tr.mean()*100:.2f}%, test {y_te.mean()*100:.2f}%)
Features     : {FEATURES}
Model        : RandomForestClassifier(n_estimators=150, max_depth=12,
               min_samples_leaf=2, class_weight='balanced_subsample')

Held-out test metrics (threshold 0.5)
  Accuracy   : {acc:.4f}
  Precision  : {prec:.4f}
  Recall     : {rec:.4f}
  F1 score   : {f1:.4f}
  ROC-AUC    : {auc:.4f}
  Confusion  : TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}

Model file   : model/model.pkl ({size_mb:.2f} MB, joblib compress=3)
"""
print(log)
with open(os.path.join(HERE, "training_log.txt"), "w") as f:
    f.write(log)
