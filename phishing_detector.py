"""
Phishing Email Detection Model
================================
Trains a Scikit-learn classifier to label emails as "Phishing" or "Safe"
using both textual (TF-IDF keyword) features and hand-engineered
structural features (URL counts, urgency language, formatting cues, etc.)

Dataset: emails_dataset.csv (subject, body, label)
    label = 1 -> Phishing
    label = 0 -> Safe / Legitimate

Run:
    python phishing_detector.py
"""

import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
print("Loading dataset...")
df = pd.read_csv("emails_dataset.csv", encoding="latin1", on_bad_lines="skip")
df["subject"] = df["subject"].fillna("")
df["body"] = df["body"].fillna("")
df["text"] = (df["subject"] + " " + df["body"]).str.strip()
df = df[df["text"].str.len() > 0].reset_index(drop=True)

print(f"Total emails: {len(df)}")
print(df["label"].value_counts().rename({0: "Safe", 1: "Phishing"}))

# ---------------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
# Suspicious keywords commonly seen in phishing / social-engineering emails
SUSPICIOUS_KEYWORDS = [
    "verify", "account", "password", "urgent", "suspend", "click here",
    "confirm", "bank", "update your", "limited time", "act now",
    "security alert", "unauthorized", "login", "credentials", "winner",
    "congratulations", "free", "invoice", "wire transfer", "ssn",
    "social security", "gift card", "immediately", "restricted", "expire"
]

URL_PATTERN = re.compile(r"http[s]?://\S+|www\.\S+")
IP_URL_PATTERN = re.compile(r"http[s]?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")


def extract_features(text: str) -> dict:
    text_lower = text.lower()
    urls = URL_PATTERN.findall(text)
    words = text.split()
    upper_words = [w for w in words if w.isupper() and len(w) > 2]

    return {
        "url_count": len(urls),
        "has_ip_url": int(bool(IP_URL_PATTERN.search(text))),
        "exclamation_count": text.count("!"),
        "suspicious_keyword_count": sum(
            text_lower.count(kw) for kw in SUSPICIOUS_KEYWORDS
        ),
        "text_length": len(text),
        "word_count": len(words),
        "uppercase_word_count": len(upper_words),
        "digit_count": sum(c.isdigit() for c in text),
        "has_dollar_sign": int("$" in text),
    }


print("Extracting structural features (URLs, keywords, formatting)...")
feature_dicts = df["text"].apply(extract_features)
feature_df = pd.DataFrame(list(feature_dicts))

# ---------------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ---------------------------------------------------------------------------
X_text = df["text"]
X_struct = feature_df
y = df["label"]

X_text_train, X_text_test, X_struct_train, X_struct_test, y_train, y_test = train_test_split(
    X_text, X_struct, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------------------
# 4. VECTORIZE TEXT (TF-IDF) + SCALE STRUCTURAL FEATURES
# ---------------------------------------------------------------------------
print("Vectorizing text with TF-IDF...")
tfidf = TfidfVectorizer(
    max_features=5000, stop_words="english", ngram_range=(1, 2), min_df=3
)
X_tfidf_train = tfidf.fit_transform(X_text_train)
X_tfidf_test = tfidf.transform(X_text_test)

scaler = MinMaxScaler()
X_struct_train_scaled = scaler.fit_transform(X_struct_train)
X_struct_test_scaled = scaler.transform(X_struct_test)

# Combine sparse TF-IDF matrix with dense structural features
X_train = hstack([X_tfidf_train, csr_matrix(X_struct_train_scaled)])
X_test = hstack([X_tfidf_test, csr_matrix(X_struct_test_scaled)])

# ---------------------------------------------------------------------------
# 5. TRAIN MODELS
# ---------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "Multinomial Naive Bayes": MultinomialNB(),
}

results = {}
print("\nTraining and evaluating models...\n")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    try:
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    except Exception:
        auc = float("nan")

    results[name] = {
        "model": model, "y_pred": y_pred,
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc
    }

    print(f"--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")
    print()

# ---------------------------------------------------------------------------
# 6. SELECT BEST MODEL (by F1-score) AND SHOW DETAILED REPORT
# ---------------------------------------------------------------------------
best_name = max(results, key=lambda k: results[k]["f1"])
best = results[best_name]
print(f"Best performing model: {best_name}\n")
print(classification_report(y_test, best["y_pred"], target_names=["Safe", "Phishing"]))

# ---------------------------------------------------------------------------
# 7. CONFUSION MATRIX (best model)
# ---------------------------------------------------------------------------
cm = confusion_matrix(y_test, best["y_pred"])

fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(cm, cmap="Blues")
ax.set_title(f"Confusion Matrix — {best_name}")
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Safe", "Phishing"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Safe", "Phishing"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig("confusion_matrix.png", dpi=150)
print("\nSaved confusion_matrix.png")

# ---------------------------------------------------------------------------
# 8. MODEL COMPARISON BAR CHART
# ---------------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(7, 4.5))
names = list(results.keys())
accs = [results[n]["accuracy"] for n in names]
f1s = [results[n]["f1"] for n in names]
x = np.arange(len(names))
width = 0.35
ax2.bar(x - width/2, accs, width, label="Accuracy")
ax2.bar(x + width/2, f1s, width, label="F1-score")
ax2.set_xticks(x); ax2.set_xticklabels(names, rotation=10)
ax2.set_ylim(0, 1.05)
ax2.set_title("Model Comparison")
ax2.legend()
fig2.tight_layout()
fig2.savefig("model_comparison.png", dpi=150)
print("Saved model_comparison.png")

# ---------------------------------------------------------------------------
# 9. TOP PREDICTIVE FEATURES (Logistic Regression coefficients)
# ---------------------------------------------------------------------------
lr_model = results["Logistic Regression"]["model"]
feature_names = list(tfidf.get_feature_names_out()) + list(X_struct.columns)
coefs = lr_model.coef_[0]
top_idx = np.argsort(coefs)[-15:][::-1]
print("\nTop 15 features indicating PHISHING (Logistic Regression):")
for i in top_idx:
    print(f"  {feature_names[i]:<25} weight={coefs[i]:.3f}")

print("\nDone. Summary metrics saved to results_summary.csv")
summary_df = pd.DataFrame({
    name: {k: v for k, v in r.items() if k not in ("model", "y_pred")}
    for name, r in results.items()
}).T
summary_df.to_csv("results_summary.csv")
