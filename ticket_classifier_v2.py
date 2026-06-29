"""
ticket_classifier_v2.py
-----------------------
Improved ML pipeline — uses category prediction as an additional
feature for priority classification (a realistic multi-stage approach).
"""

import re
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import hstack, csr_matrix

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
STOPWORDS = {
    "i","me","my","we","our","you","your","he","him","she","her","it","its",
    "they","them","their","what","which","who","this","that","these","those",
    "am","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","will","would","shall","should","may","might","must",
    "can","could","a","an","the","and","but","if","or","as","at","by","for",
    "with","about","to","from","in","on","not","no","so","up","out","any",
    "very","just","also","there","then","than","too","of","into","through",
}

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)

# ──────────────────────────────────────────────────────────────
print("=" * 62)
print("  SUPPORT TICKET CLASSIFIER v2 — FUTURE INTERNS ML TASK 2")
print("=" * 62)

df = pd.read_csv("/home/claude/FUTURE_ML_02/data/support_tickets.csv",
                 index_col="ticket_id")
df["clean_text"] = df["ticket_text"].apply(clean_text)

X = df["clean_text"]
y_cat = df["category"]
y_pri = df["priority"]

X_train, X_test, yc_train, yc_test, yp_train, yp_test = train_test_split(
    X, y_cat, y_pri, test_size=0.20, random_state=42, stratify=y_cat
)

print(f"  Dataset : {len(df):,} tickets")
print(f"  Train   : {len(X_train):,}  |  Test : {len(X_test):,}")

# ──────────────────────────────────────────────────────────────
# STAGE 1 — Category classification
# ──────────────────────────────────────────────────────────────
cat_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=15000,
                               sublinear_tf=True, min_df=2)),
    ("clf",   LogisticRegression(max_iter=1000, C=5.0, random_state=42)),
])
cat_pipe.fit(X_train, yc_train)
cat_pred_test  = cat_pipe.predict(X_test)
cat_pred_train = cat_pipe.predict(X_train)

cat_acc = accuracy_score(yc_test, cat_pred_test)
print(f"\n{'─'*62}")
print(f"  STAGE 1 — CATEGORY CLASSIFIER")
print(f"{'─'*62}")
print(f"  Accuracy : {cat_acc:.4f}")
print(classification_report(yc_test, cat_pred_test, zero_division=0))

# ──────────────────────────────────────────────────────────────
# STAGE 2 — Priority classification (text + predicted category)
# ──────────────────────────────────────────────────────────────
# Encode predicted categories as one-hot features
le = LabelEncoder()
le.fit(y_cat)

tfidf_pri = TfidfVectorizer(ngram_range=(1,2), max_features=15000,
                             sublinear_tf=True, min_df=2)
X_train_tfidf = tfidf_pri.fit_transform(X_train)
X_test_tfidf  = tfidf_pri.transform(X_test)

# Add category one-hot column
def cat_feature(cat_labels):
    enc = le.transform(cat_labels)
    n_classes = len(le.classes_)
    mat = np.zeros((len(enc), n_classes))
    for i, c in enumerate(enc):
        mat[i, c] = 1.0
    return csr_matrix(mat * 3.0)   # weight category signal higher

X_train_aug = hstack([X_train_tfidf, cat_feature(cat_pred_train)])
X_test_aug  = hstack([X_test_tfidf,  cat_feature(cat_pred_test)])

pri_clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced",
                              random_state=42)
pri_clf.fit(X_train_aug, yp_train)
pri_pred = pri_clf.predict(X_test_aug)
pri_acc  = accuracy_score(yp_test, pri_pred)

print(f"\n{'─'*62}")
print(f"  STAGE 2 — PRIORITY CLASSIFIER (text + category feature)")
print(f"{'─'*62}")
print(f"  Accuracy : {pri_acc:.4f}")
print(classification_report(yp_test, pri_pred, zero_division=0))

# ──────────────────────────────────────────────────────────────
# SAVE MODELS
# ──────────────────────────────────────────────────────────────
with open("/home/claude/FUTURE_ML_02/models/category_model.pkl", "wb") as f:
    pickle.dump(cat_pipe, f)

pri_bundle = {"tfidf": tfidf_pri, "clf": pri_clf, "le": le}
with open("/home/claude/FUTURE_ML_02/models/priority_model.pkl", "wb") as f:
    pickle.dump(pri_bundle, f)

print("\n  ✅ Models saved.")

# ──────────────────────────────────────────────────────────────
# VISUALISATIONS
# ──────────────────────────────────────────────────────────────
palette = {
    "Billing": "#4C9BE8", "Technical Issue": "#E8624C",
    "Account": "#6DBF7E", "General Query": "#F0A500",
    "High": "#E8624C", "Medium": "#F0A500", "Low": "#6DBF7E",
}

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("Support Ticket ML System — Evaluation Dashboard",
             fontsize=16, fontweight="bold", y=0.99)

# Distribution: category
cc = df["category"].value_counts()
axes[0,0].bar(cc.index, cc.values,
              color=[palette[c] for c in cc.index], edgecolor="white")
axes[0,0].set_title("Ticket Category Distribution", fontweight="bold")
axes[0,0].set_ylabel("Count")
for i, v in enumerate(cc.values):
    axes[0,0].text(i, v+8, str(v), ha="center", fontsize=10, fontweight="bold")

# Distribution: priority
pc = df["priority"].value_counts().reindex(["High","Medium","Low"])
axes[0,1].bar(pc.index, pc.values,
              color=[palette[p] for p in pc.index], edgecolor="white")
axes[0,1].set_title("Ticket Priority Distribution", fontweight="bold")
axes[0,1].set_ylabel("Count")
for i, v in enumerate(pc.values):
    axes[0,1].text(i, v+8, str(v), ha="center", fontsize=10, fontweight="bold")

# Confusion matrix: category
cats = ["Billing","Technical Issue","Account","General Query"]
cm_cat = confusion_matrix(yc_test, cat_pred_test, labels=cats)
sns.heatmap(cm_cat, annot=True, fmt="d", cmap="Blues", ax=axes[1,0],
            xticklabels=["Billing","Tech","Account","General"],
            yticklabels=["Billing","Tech","Account","General"],
            linewidths=0.5, cbar=False)
axes[1,0].set_title(f"Category Classifier — Confusion Matrix\n(Accuracy: {cat_acc:.2%})",
                    fontweight="bold")
axes[1,0].set_ylabel("Actual"); axes[1,0].set_xlabel("Predicted")

# Confusion matrix: priority
pris = ["High","Medium","Low"]
cm_pri = confusion_matrix(yp_test, pri_pred, labels=pris)
sns.heatmap(cm_pri, annot=True, fmt="d", cmap="Oranges", ax=axes[1,1],
            xticklabels=pris, yticklabels=pris,
            linewidths=0.5, cbar=False)
axes[1,1].set_title(f"Priority Classifier — Confusion Matrix\n(Accuracy: {pri_acc:.2%})",
                    fontweight="bold")
axes[1,1].set_ylabel("Actual"); axes[1,1].set_xlabel("Predicted")

plt.tight_layout()
fig.savefig("/home/claude/FUTURE_ML_02/outputs/evaluation_dashboard.png",
            dpi=150, bbox_inches="tight")

# Per-class F1
fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
fig2.suptitle("Per-Class F1 Score Breakdown", fontsize=14, fontweight="bold")

f1_cats = f1_score(yc_test, cat_pred_test, labels=cats, average=None)
bars = axes2[0].barh(cats, f1_cats, color=[palette[c] for c in cats], edgecolor="white")
axes2[0].set_xlim(0, 1.1); axes2[0].set_title("Category F1 per Class", fontweight="bold")
axes2[0].set_xlabel("F1 Score")
for bar, val in zip(bars, f1_cats):
    axes2[0].text(val+0.01, bar.get_y()+bar.get_height()/2,
                  f"{val:.3f}", va="center", fontsize=10, fontweight="bold")

f1_pris = f1_score(yp_test, pri_pred, labels=pris, average=None)
bars2 = axes2[1].barh(pris, f1_pris, color=[palette[p] for p in pris], edgecolor="white")
axes2[1].set_xlim(0, 1.1); axes2[1].set_title("Priority F1 per Class", fontweight="bold")
axes2[1].set_xlabel("F1 Score")
for bar, val in zip(bars2, f1_pris):
    axes2[1].text(val+0.01, bar.get_y()+bar.get_height()/2,
                  f"{val:.3f}", va="center", fontsize=10, fontweight="bold")

plt.tight_layout()
fig2.savefig("/home/claude/FUTURE_ML_02/outputs/f1_scores.png",
             dpi=150, bbox_inches="tight")
print("  ✅ Visualisations saved.")

# ──────────────────────────────────────────────────────────────
# DEMO PREDICTIONS
# ──────────────────────────────────────────────────────────────
def predict_ticket(text):
    cleaned = clean_text(text)
    cat  = cat_pipe.predict([cleaned])[0]
    tfidf_vec  = tfidf_pri.transform([cleaned])
    cat_vec    = cat_feature([cat])
    aug        = hstack([tfidf_vec, cat_vec])
    pri  = pri_clf.predict(aug)[0]
    return cat, pri

demo_tickets = [
    "I was charged twice this month. My refund has not been processed yet.",
    "The app crashes every time I open the dashboard. This is blocking my work.",
    "Please help me recover my account — I forgot my password and email.",
    "Do you offer a student discount for your premium subscription plan?",
    "API is returning 500 internal server errors on all POST requests.",
    "I need to update my billing address and payment card details.",
    "How long does it take to process a refund once it is approved?",
    "My account was suspended without any warning or explanation.",
]

print(f"\n{'─'*62}")
print("  DEMO PREDICTIONS")
print(f"{'─'*62}")
print(f"{'#':<3} {'Ticket (truncated)':<52} {'Category':<18} {'Priority'}")
print("-" * 95)
for i, ticket in enumerate(demo_tickets, 1):
    cat, pri = predict_ticket(ticket)
    short = (ticket[:49] + "...") if len(ticket) > 52 else ticket
    print(f"{i:<3} {short:<52} {cat:<18} {pri}")

# ──────────────────────────────────────────────────────────────
# SUMMARY
# ──────────────────────────────────────────────────────────────
print(f"\n{'='*62}")
print("  FINAL METRICS SUMMARY")
print(f"{'='*62}")
print(f"  Category Classifier  (Logistic Regression + TF-IDF)")
print(f"    Accuracy  : {cat_acc:.4f}")
macro_f1_cat = f1_score(yc_test, cat_pred_test, average="macro")
print(f"    Macro F1  : {macro_f1_cat:.4f}")
print(f"\n  Priority Classifier  (LR + TF-IDF + Category Feature)")
print(f"    Accuracy  : {pri_acc:.4f}")
macro_f1_pri = f1_score(yp_test, pri_pred, average="macro")
print(f"    Macro F1  : {macro_f1_pri:.4f}")
print(f"{'='*62}\n")
