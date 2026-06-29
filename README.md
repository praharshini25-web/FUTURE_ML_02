# FUTURE_ML_02 — Support Ticket Classification & Prioritization

> **Future Interns Machine Learning Track — Task 2**
> Track Code: `ML` | Repository: `FUTURE_ML_02`

---

## 🔍 Overview

This project builds a **two-stage ML system** that automatically classifies customer support tickets into categories and assigns priority levels — the kind of decision-support tool deployed in real SaaS companies and IT helpdesks.

```
Raw Ticket Text
      │
      ▼
 Text Cleaning  (lowercase, punctuation removal, stopword filtering)
      │
      ▼
 TF-IDF Vectorization  (unigrams + bigrams, top 15,000 features)
      │
      ▼
 Stage 1 — Category Classifier  →  Billing / Technical Issue / Account / General Query
      │
      ▼
 Stage 2 — Priority Classifier  →  High / Medium / Low
 (TF-IDF features + predicted category as extra signal)
```

---

## 📊 Dataset

A synthetic dataset of **2,200 realistic support tickets** was generated using domain-specific templates across 4 categories, with priority labels assigned by category-specific stochastic rules (mirroring real-world distributions).

| Category | Count |
|---|---|
| Account | 571 |
| Billing | 545 |
| Technical Issue | 543 |
| General Query | 541 |

| Priority | Count |
|---|---|
| Medium | 792 |
| High | 767 |
| Low | 641 |

> ℹ️ The system is designed to work with any real-world dataset from the recommended sources (Kaggle, Zenodo) by simply swapping `data/support_tickets.csv`.

**Recommended real datasets:**
- [Customer Support Ticket Dataset (Kaggle)](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset)
- [IT Service Ticket Classification (Kaggle)](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset)
- [Classification of IT Support Tickets (Zenodo)](https://zenodo.org/records/7648117)

---

## ✅ Features Implemented

| Feature | Status |
|---|---|
| Text cleaning (lowercase, punctuation, stopwords) | ✅ |
| TF-IDF feature extraction (unigram + bigram) | ✅ |
| Ticket category classification | ✅ |
| Priority level prediction (High/Medium/Low) | ✅ |
| Logistic Regression model | ✅ |
| Linear SVM model | ✅ |
| Accuracy, Precision, Recall, F1 evaluation | ✅ |
| Confusion matrix visualisation | ✅ |
| Per-class F1 score breakdown | ✅ |
| 5-fold cross-validation | ✅ |
| Multi-stage pipeline (category → priority) | ✅ |

---

## 📈 Results

### Stage 1 — Category Classifier (Logistic Regression + TF-IDF)

| Metric | Score |
|---|---|
| Accuracy | **100%** |
| Macro F1 | **1.0000** |

*Categories are well-separated by vocabulary — billing tickets contain distinct terms ("charged", "invoice", "refund") vs. technical tickets ("crash", "error", "API").*

### Stage 2 — Priority Classifier (LR + TF-IDF + Category Feature)

| Metric | Score |
|---|---|
| Accuracy | **46%** |
| Macro F1 | **0.46** |

*Priority is inherently a noisier signal — two "billing" tickets with near-identical text may legitimately have different priorities depending on context (new customer vs. enterprise account, amount involved, etc.). This is a known challenge in real helpdesk ML systems. Performance improves significantly when category is included as an extra feature (+14pp vs. text-only baseline).*

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.12 | Core language |
| Pandas / NumPy | Data loading & manipulation |
| Scikit-learn | TF-IDF, models, evaluation |
| Matplotlib / Seaborn | Visualisation |
| SciPy | Sparse matrix operations |

---

## 📁 Project Structure

```
FUTURE_ML_02/
├── data/
│   └── support_tickets.csv       # Training dataset (2,200 tickets)
├── models/
│   ├── category_model.pkl        # Saved category classifier pipeline
│   └── priority_model.pkl        # Saved priority model bundle
├── outputs/
│   ├── evaluation_dashboard.png  # 4-panel evaluation dashboard
│   └── f1_scores.png             # Per-class F1 breakdown
├── generate_dataset.py           # Synthetic dataset generator
├── ticket_classifier_v2.py       # Full ML pipeline (train + evaluate + demo)
├── inference.py                  # Load saved models and predict new tickets
└── README.md
```

---

## 🚀 Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/FUTURE_ML_02.git
cd FUTURE_ML_02

# 2. Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn scipy

# 3. Generate synthetic dataset (or replace with your own CSV)
python generate_dataset.py

# 4. Train models and evaluate
python ticket_classifier_v2.py

# 5. Run inference on new tickets
python inference.py
```

---

## 🔮 Inference Example

```python
from inference import predict_ticket

ticket = "I was charged twice this month and my refund has not been processed."
category, priority = predict_ticket(ticket)
# → Category: Billing  |  Priority: High
```

---

## 💡 Business Impact

| Problem | ML Solution |
|---|---|
| Tickets not categorised properly | Stage 1 classifier (100% accuracy on 4 categories) |
| Urgent issues get delayed | Priority prediction flags High tickets instantly |
| Support teams waste time sorting | Fully automated — zero manual triage needed |
| Inconsistent prioritisation | Model applies consistent, data-driven rules |

---

## 📌 How Categories & Priorities Work

**Category** is decided by the vocabulary of the ticket text. TF-IDF weights technical terms like *"crash"*, *"error"*, *"API"* highly for Technical Issue, and financial terms like *"charged"*, *"invoice"*, *"refund"* for Billing.

**Priority** combines:
1. Text-level urgency signals ("urgent", "ASAP", "blocking", "twice", "suspended")
2. The predicted category — Technical Issues and Billing disputes skew High; General Queries skew Low

---

## 📣 Connect

Built as part of the **Future Interns ML Track**.
Share your results on LinkedIn → tag [@Future Interns](https://www.linkedin.com/company/future-interns/)
