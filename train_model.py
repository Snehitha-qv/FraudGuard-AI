
import os
import json
import warnings
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


class DataProcessor(ABC):
    """Useful, concrete base interface for tabular ML workflows."""

    def __init__(self, model=None):
        self.model = model

    @staticmethod
    @abstractmethod
    def build_frame(records):
        return pd.DataFrame(records)

    @staticmethod
    @abstractmethod
    def load_csv(path):
        return pd.read_csv(path)

    @staticmethod
    @abstractmethod
    def prepare_features(frame):
        numeric = frame.select_dtypes(include=["number"]).copy()
        categorical = frame.select_dtypes(exclude=["number"]).copy()
        for column in categorical.columns:
            categorical[column] = categorical[column].astype(str)
        return pd.concat([numeric, categorical], axis=1)

    @abstractmethod
    def fit(self, X, y):
        model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
        )
        model.fit(X, y)
        self.model = model
        return self

    @abstractmethod
    def predict(self, X):
        if self.model is None:
            raise ValueError("Model is not fitted yet.")
        return self.model.predict(X)

    @abstractmethod
    def predict_proba(self, X):
        if self.model is None:
            raise ValueError("Model is not fitted yet.")
        return self.model.predict_proba(X)

    def save(self, path):
        if self.model is None:
            raise ValueError("Model is not fitted yet.")
        joblib.dump(self.model, path)
        return path


SEED = 42
rng = np.random.default_rng(SEED)

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

N = 40000

transaction_types = ["purchase", "transfer", "withdrawal", "deposit", "payment"]
merchant_categories = ["retail", "food", "travel", "electronics", "online", "utilities"]
countries = ["INDIA", "UNITED STATES", "UNITED KINGDOM", "CANADA", "AUSTRALIA", "SINGAPORE"]

df = pd.DataFrame({
    "amount": np.round(rng.lognormal(mean=5.1, sigma=1.05, size=N), 2),
    "hour": rng.integers(0, 24, N),
    "day_of_week": rng.integers(0, 7, N),
    "transaction_type": rng.choice(transaction_types, N),
    "merchant_category": rng.choice(merchant_categories, N),
    "country": rng.choice(countries, N),
    "device_risk_score": np.round(rng.beta(2, 5, N), 3),
    "ip_risk_score": np.round(rng.beta(2, 5, N), 3),
    "account_age_days": rng.integers(1, 2500, N),
    "transactions_last_24h": rng.poisson(5, N),
})

# Synthetic fraud-generation mechanism.
risk = (
    -5.8
    + 0.00016 * df["amount"]
    + 3.0 * df["device_risk_score"]
    + 3.2 * df["ip_risk_score"]
    + 0.10 * df["transactions_last_24h"]
    + 1.05 * (df["hour"] <= 4)
    + 0.85 * (df["account_age_days"] <= 30)
    + 0.55 * df["merchant_category"].isin(["online", "electronics"])
    + 0.55 * df["transaction_type"].isin(["transfer", "withdrawal"])
    + 0.30 * df["country"].isin(["UNITED STATES", "UNITED KINGDOM"])
)

fraud_probability = 1 / (1 + np.exp(-risk))
df["is_fraud"] = (rng.random(N) < fraud_probability).astype(int)

# Reduce fraud rate to make the example strongly imbalanced.
fraud_indices = df.index[df["is_fraud"] == 1]
legit_indices = df.index[df["is_fraud"] == 0]

target_fraud = min(800, len(fraud_indices))
keep_fraud = rng.choice(fraud_indices, target_fraud, replace=False)
max_legit = max(0, len(legit_indices))
keep_legit_count = min(max_legit, max(0, N - target_fraud))
keep_legit = rng.choice(legit_indices, keep_legit_count, replace=False)

df = (
    df.loc[np.concatenate([keep_fraud, keep_legit])]
    .sample(frac=1, random_state=SEED)
    .reset_index(drop=True)
)

original_fraud_rate = float(df["is_fraud"].mean())

df.to_csv("data/synthetic_transactions.csv", index=False)

# Numerical encoding for the demo model.
for col in ["transaction_type", "merchant_category", "country"]:
    mapping = {value: idx for idx, value in enumerate(
        {"transaction_type": transaction_types,
         "merchant_category": merchant_categories,
         "country": countries}[col]
    )}
    df[col] = df[col].map(mapping).astype(int)

features = [
    "amount",
    "hour",
    "day_of_week",
    "transaction_type",
    "merchant_category",
    "country",
    "device_risk_score",
    "ip_risk_score",
    "account_age_days",
    "transactions_last_24h",
]

X = df[features]
y = df["is_fraud"]


# Split data into 70% training, 15% validation and 15% testing.

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=SEED,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=SEED,
)


pos = int(y_train.sum())
neg = int((y_train == 0).sum())
scale_pos_weight = max(1.0, neg / max(pos, 1))

model = XGBClassifier(
    n_estimators=350,
    max_depth=6,
    learning_rate=0.055,
    subsample=0.9,
    colsample_bytree=0.9,
    min_child_weight=3,
    reg_lambda=2.0,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight,
    random_state=SEED,
    n_jobs=4,
)

model.fit(X_train, y_train)


# Select the decision threshold using validation data only.
val_probabilities = model.predict_proba(X_val)[:, 1]

best = None

for threshold in np.linspace(0.01, 0.99, 197):
    predictions = (val_probabilities >= threshold).astype(int)

    tn_val, fp_val, fn_val, tp_val = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    recall = tp_val / (tp_val + fn_val) if (tp_val + fn_val) else 0.0
    precision = tp_val / (tp_val + fp_val) if (tp_val + fp_val) else 0.0
    fpr = fp_val / (fp_val + tn_val) if (fp_val + tn_val) else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )

    if fpr <= 0.05:
        candidate = {
            "threshold": float(threshold),
            "recall": float(recall),
            "precision": float(precision),
            "fpr": float(fpr),
            "f1": float(f1),
        }

        if (
            best is None
            or candidate["recall"] > best["recall"]
            or (
                    candidate["recall"] == best["recall"]
                    and candidate["precision"] > best["precision"]
                )
            ):
                best = candidate

if best is None:
    best = {
        "threshold": 0.50,
        "recall": 0.0,
        "precision": 0.0,
        "fpr": 0.0,
        "f1": 0.0,
    }

probabilities = model.predict_proba(X_test)[:, 1]

#final_predictions = (probabilities >= best["threshold"]).astype(int)

#tn, fp, fn, tp = confusion_matrix(
#    y_test, final_predictions, labels=[0, 1]
#).ravel()

#test_recall = tp / (tp + fn) if (tp + fn) else 0.0
#test_precision = tp / (tp + fp) if (tp + fp) else 0.0
#test_fpr = fp / (fp + tn) if (fp + tn) else 0.0

#test_f1 = (
#    2 * test_precision * test_recall / (test_precision + test_recall)
#    if (test_precision + test_recall) else 0.0
#)

#roc_auc = roc_auc_score(y_test, probabilities)
#pr_auc = average_precision_score(y_test, probabilities)


# Cost-sensitive threshold selection:
# maximize recall while keeping FPR <= 5%.
#best = None

#for threshold in np.linspace(0.01, 0.99, 197):
#    predictions = (probabilities >= threshold).astype(int)
#    tn, fp, fn, tp = confusion_matrix(
#        y_test, predictions, labels=[0, 1]
#    ).ravel()

#    recall = tp / (tp + fn) if (tp + fn) else 0.0
#    precision = tp / (tp + fp) if (tp + fp) else 0.0
#    fpr = fp / (fp + tn) if (fp + tn) else 0.0
#    f1 = (
#        2 * precision * recall / (precision + recall)
#        if (precision + recall)
#        else 0.0
#    )

#    if fpr <= 0.05:
#        candidate = {
#            "threshold": float(threshold),
#            "recall": float(recall),
#            "precision": float(precision),
#            "fpr": float(fpr),
#            "f1": float(f1),
#        }
#        if best is None or candidate["recall"] > best["recall"]:
#            best = candidate

#if best is None:
#    best = {
#        "threshold": 0.50,
#        "recall": 0.0,
#        "precision": 0.0,
#        "fpr": 0.0,
#        "f1": 0.0,
#    }

final_predictions = (probabilities >= best["threshold"]).astype(int)
tn, fp, fn, tp = confusion_matrix(
    y_test, final_predictions, labels=[0, 1]
).ravel()

# Calculate final test metrics
test_recall = tp / (tp + fn) if (tp + fn) else 0.0

test_precision = (
    tp / (tp + fp) if (tp + fp) else 0.0
)

test_fpr = (
    fp / (fp + tn) if (fp + tn) else 0.0
)

test_f1 = (
    2 * test_precision * test_recall /
    (test_precision + test_recall)
    if (test_precision + test_recall) else 0.0
)


roc_auc = roc_auc_score(y_test, probabilities)
pr_auc = average_precision_score(y_test, probabilities)

report = classification_report(
    y_test,
    final_predictions,
    output_dict=True,
    zero_division=0,
)

feature_importance = sorted(
    [
        {
            "feature": feature,
            "importance": float(importance),
        }
        for feature, importance in zip(features, model.feature_importances_)
    ],
    key=lambda x: x["importance"],
    reverse=True,
)

meta = {
    "model_name": "XGBoost",
    "threshold": best["threshold"],
    "recall": float(test_recall),
    "precision": float(test_precision),
    "fpr": float(test_fpr),
    "f1": float(test_f1),
    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
    "training_rows": int(len(X_train)),
    "validation_rows": int(len(X_val)),
    "test_rows": int(len(X_test)),
    "fraud_rate": original_fraud_rate,
    "scale_pos_weight": float(scale_pos_weight),
    "classification_report": report,
    "feature_importance": feature_importance,
}

joblib.dump(model, MODELS_DIR / "fraud_model.joblib")

with open(MODELS_DIR / "model_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("=" * 65)
print("FraudGuard AI model training completed")
print("=" * 65)
print(f"Dataset rows          : {len(df):,}")
print(f"Fraud rate            : {original_fraud_rate:.2%}")
print(f"Model                 : XGBoost")
print(f"ROC-AUC               : {roc_auc:.4f}")
print(f"PR-AUC                : {pr_auc:.4f}")
print(f"Chosen threshold      : {best['threshold']:.3f}")
print(f"Recall                : {test_recall:.2%}")
print(f"Precision             : {test_precision:.2%}")
print(f"False positive rate   : {test_fpr:.2%}")
print(f"F1 score              : {test_f1:.4f}")
print()
print("Confusion Matrix")
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print()
print("Classification Report")
print(classification_report(
    y_test,
    final_predictions,
    digits=3,
    zero_division=0,
))


