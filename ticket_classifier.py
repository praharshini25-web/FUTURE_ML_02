"""
ticket_classifier.py
--------------------
Full ML pipeline for support ticket classification and prioritization.

Steps:
  1. Load & explore data
  2. Text preprocessing (cleaning, stopword removal)
  3. Feature extraction (TF-IDF)
  4. Train category classifier  (Logistic Regression + SVM)
  5. Train priority classifier  (Logistic Regression + SVM)
  6. Evaluate with accuracy, precision, recall, F1
  7. Save best models + generate visual reports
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

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ──────────────────────────────────────────────────────────────
DATA_PATH    = "/home/claude/FUTURE_ML_02/data/support_tickets.csv"
MODEL_DIR    = "/home/claude/FUTURE_ML_02/models/"
OUTPUT_DIR   = "/home/claude/FUTURE_ML_02/outputs/"

STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "may", "might", "must", "can", "could", "a", "an", "the", "and", "but", "if",
    "or", "as", "at", "by", "for", "with", "about", "to", "from", "in", "on",
    "not", "no", "so", "up", "out", "any", "very", "just", "also", "there",
    "then", "than", "too", "of", "into", "through",
}

# ──────────────────────────────────────────────────────────────
# 2. TEXT PREPROCESSING
# ──────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Clean a raw support ticket:
      - Lowercase
      - Remove punctuation / special chars
      - Remove stopwords
      - Strip extra whitespace
    """
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)      # keep only alphanumeric
    text = re.sub(r"\s+", " ", text).strip()        # collapse whitespace
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


# ──────────────────────────────────────────────────────────────
# 3. LOAD & PREPROCESS DATA
# ──────────────────────────────────────────────────────────────
print("=" * 60)
print("  SUPPORT TICKET CLASSIFIER — FUTURE INTERNS ML TASK 2")
print("=" * 60)

df = pd.read_csv(DATA_PATH, index_col="ticket_id")
print(f"\n✅ Loaded {len(df):,} tickets")
print(f"\nCategory distribution:\n{df['category'].value_counts()}")
print(f"\nPriority distribution:\n{df['priority'].value_counts()}")

df["clean_text"] = df["ticket_text"].apply(clean_text)
print(f"\n✅ Text preprocessing complete")
print(f"   Sample raw:   {df['ticket_text'].iloc[0][:80]}...")
print(f"   Sample clean: {df['clean_text'].iloc[0][:80]}...")


# ──────────────────────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT
# ──────────────────────────────────────────────────────────────
X = df["clean_text"]
y_cat = df["category"]
y_pri = df["priority"]

X_train, X_test, yc_train, yc_test = train_test_split(
    X, y_cat, test_size=0.20, random_state=42, stratify=y_cat
)
_, _, yp_train, yp_test = train_test_split(
    X, y_pri, test_size=0.20, random_state=42, stratify=y_pri
)

print(f"\n✅ Train/test split: {len(X_train)} train | {len(X_test)} test")


# ──────────────────────────────────────────────────────────────
# 5. BUILD PIPELINES
# ──────────────────────────────────────────────────────────────
def make_pipeline(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=15_000,
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", clf),
    ])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=5.0, random_state=42),
    "Linear SVM":          LinearSVC(max_iter=2000, C=1.0, random_state=42),
}


# ──────────────────────────────────────────────────────────────
# 6. TRAIN & EVALUATE BOTH TASKS
# ──────────────────────────────────────────────────────────────
results = {}

def train_and_evaluate(task_name, y_train, y_test, label_order=None):
    print(f"\n{'─'*60}")
    print(f"  TASK: {task_name.upper()}")
    print(f"{'─'*60}")
    best_acc, best_name, best_pipe = 0, None, None

    for name, clf in models.items():
        pipe = make_pipeline(clf)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        cv_scores = cross_val_score(pipe, X, 
                                    y_cat if task_name == "Category" else y_pri,
                                    cv=5, scoring="accuracy")

        print(f"\n  [{name}]")
        print(f"    Test Accuracy : {acc:.4f}")
        print(f"    CV Accuracy   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(classification_report(y_test, y_pred, zero_division=0))

        if acc > best_acc:
            best_acc, best_name, best_pipe = acc, name, pipe
            best_pred = y_pred

    print(f"\n  ✅ Best model for {task_name}: {best_name} (acc={best_acc:.4f})")

    # Save best model
    fname = f"{MODEL_DIR}{task_name.lower().replace(' ','_')}_model.pkl"
    with open(fname, "wb") as f:
        pickle.dump(best_pipe, f)
    print(f"     Model saved → {fname}")

    results[task_name] = {
        "model": best_name,
        "accuracy": best_acc,
        "pipeline": best_pipe,
        "y_test": y_test,
        "y_pred": best_pred,
    }


train_and_evaluate("Category", yc_train, yc_test,
                   label_order=["Billing","Technical Issue","Account","General Query"])
train_and_evaluate("Priority", yp_train, yp_test,
                   label_order=["High","Medium","Low"])


# ──────────────────────────────────────────────────────────────
# 7. VISUALISATIONS
# ──────────────────────────────────────────────────────────────
print(f"\n{'─'*60}")
print("  GENERATING VISUALISATIONS")
print(f"{'─'*60}")

palette = {
    "Billing": "#4C9BE8",
    "Technical Issue": "#E8624C",
    "Account": "#6DBF7E",
    "General Query": "#F0A500",
    "High": "#E8624C",
    "Medium": "#F0A500",
    "Low": "#6DBF7E",
}

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("Support Ticket Classifier — Evaluation Dashboard",
             fontsize=16, fontweight="bold", y=0.98)

# ── Plot 1: Category distribution
cat_counts = df["category"].value_counts()
colors1 = [palette.get(c, "#888") for c in cat_counts.index]
axes[0, 0].bar(cat_counts.index, cat_counts.values, color=colors1, edgecolor="white", linewidth=1.2)
axes[0, 0].set_title("Ticket Category Distribution", fontweight="bold")
axes[0, 0].set_ylabel("Count")
axes[0, 0].set_xlabel("")
for i, v in enumerate(cat_counts.values):
    axes[0, 0].text(i, v + 5, str(v), ha="center", fontsize=10, fontweight="bold")

# ── Plot 2: Priority distribution
pri_counts = df["priority"].value_counts().reindex(["High","Medium","Low"])
colors2 = [palette.get(p, "#888") for p in pri_counts.index]
axes[0, 1].bar(pri_counts.index, pri_counts.values, color=colors2, edgecolor="white", linewidth=1.2)
axes[0, 1].set_title("Ticket Priority Distribution", fontweight="bold")
axes[0, 1].set_ylabel("Count")
for i, v in enumerate(pri_counts.values):
    axes[0, 1].text(i, v + 5, str(v), ha="center", fontsize=10, fontweight="bold")

# ── Plot 3: Confusion matrix — Category
cm_cat = confusion_matrix(results["Category"]["y_test"],
                          results["Category"]["y_pred"],
                          labels=["Billing","Technical Issue","Account","General Query"])
sns.heatmap(cm_cat, annot=True, fmt="d", cmap="Blues", ax=axes[1, 0],
            xticklabels=["Billing","Tech","Account","General"],
            yticklabels=["Billing","Tech","Account","General"],
            linewidths=0.5, cbar=False)
axes[1, 0].set_title(f"Category Classifier — Confusion Matrix\n(Acc: {results['Category']['accuracy']:.2%})",
                     fontweight="bold")
axes[1, 0].set_ylabel("Actual")
axes[1, 0].set_xlabel("Predicted")

# ── Plot 4: Confusion matrix — Priority
cm_pri = confusion_matrix(results["Priority"]["y_test"],
                          results["Priority"]["y_pred"],
                          labels=["High","Medium","Low"])
sns.heatmap(cm_pri, annot=True, fmt="d", cmap="Oranges", ax=axes[1, 1],
            xticklabels=["High","Medium","Low"],
            yticklabels=["High","Medium","Low"],
            linewidths=0.5, cbar=False)
axes[1, 1].set_title(f"Priority Classifier — Confusion Matrix\n(Acc: {results['Priority']['accuracy']:.2%})",
                     fontweight="bold")
axes[1, 1].set_ylabel("Actual")
axes[1, 1].set_xlabel("Predicted")

plt.tight_layout()
fig.savefig(f"{OUTPUT_DIR}evaluation_dashboard.png", dpi=150, bbox_inches="tight")
print(f"  ✅ Saved: evaluation_dashboard.png")


# ── Plot 5: Per-class F1 scores (Category)
from sklearn.metrics import f1_score
cats = ["Billing","Technical Issue","Account","General Query"]
f1_cats = f1_score(results["Category"]["y_test"],
                   results["Category"]["y_pred"],
                   labels=cats, average=None)

fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
fig2.suptitle("Per-Class Performance Breakdown", fontsize=14, fontweight="bold")

colors3 = [palette.get(c, "#888") for c in cats]
bars = axes2[0].barh(cats, f1_cats, color=colors3, edgecolor="white")
axes2[0].set_xlim(0, 1.1)
axes2[0].set_title("Category — F1 Score per Class", fontweight="bold")
axes2[0].set_xlabel("F1 Score")
for bar, val in zip(bars, f1_cats):
    axes2[0].text(val + 0.01, bar.get_y() + bar.get_height()/2,
                  f"{val:.3f}", va="center", fontsize=10, fontweight="bold")

pris = ["High","Medium","Low"]
f1_pris = f1_score(results["Priority"]["y_test"],
                   results["Priority"]["y_pred"],
                   labels=pris, average=None)
colors4 = [palette.get(p, "#888") for p in pris]
bars2 = axes2[1].barh(pris, f1_pris, color=colors4, edgecolor="white")
axes2[1].set_xlim(0, 1.1)
axes2[1].set_title("Priority — F1 Score per Class", fontweight="bold")
axes2[1].set_xlabel("F1 Score")
for bar, val in zip(bars2, f1_pris):
    axes2[1].text(val + 0.01, bar.get_y() + bar.get_height()/2,
                  f"{val:.3f}", va="center", fontsize=10, fontweight="bold")

plt.tight_layout()
fig2.savefig(f"{OUTPUT_DIR}f1_scores.png", dpi=150, bbox_inches="tight")
print(f"  ✅ Saved: f1_scores.png")


# ──────────────────────────────────────────────────────────────
# 8. DEMO — PREDICT NEW TICKETS
# ──────────────────────────────────────────────────────────────
cat_model = results["Category"]["pipeline"]
pri_model = results["Priority"]["pipeline"]

demo_tickets = [
    "I was charged twice this month and my refund has not been processed.",
    "The app keeps crashing whenever I try to open the dashboard.",
    "Please help me recover access to my account — I forgot my password.",
    "Do you offer a student discount for your premium plan?",
    "API is returning 500 errors on all POST requests since yesterday.",
    "I need to update my billing address and payment card details.",
]

print(f"\n{'─'*60}")
print("  DEMO PREDICTIONS ON NEW TICKETS")
print(f"{'─'*60}")
print(f"{'Ticket':<60} | {'Category':<18} | {'Priority'}")
print("-" * 95)
for ticket in demo_tickets:
    cleaned = clean_text(ticket)
    cat  = cat_model.predict([cleaned])[0]
    pri  = pri_model.predict([cleaned])[0]
    short = (ticket[:57] + "...") if len(ticket) > 60 else ticket
    print(f"{short:<60} | {cat:<18} | {pri}")


# ──────────────────────────────────────────────────────────────
# 9. SUMMARY
# ──────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("  FINAL RESULTS SUMMARY")
print(f"{'='*60}")
print(f"  Category Classifier  →  {results['Category']['model']}")
print(f"    Accuracy : {results['Category']['accuracy']:.4f}")
print(f"  Priority Classifier  →  {results['Priority']['model']}")
print(f"    Accuracy : {results['Priority']['accuracy']:.4f}")
print(f"\n  Saved models  → {MODEL_DIR}")
print(f"  Saved visuals → {OUTPUT_DIR}")
print(f"{'='*60}\n")
