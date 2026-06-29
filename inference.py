"""
inference.py
------------
Load the saved models and predict category + priority for any new ticket.

Usage:
    python inference.py
    
    -- or import in your own code --
    from inference import predict_ticket
    category, priority = predict_ticket("My invoice was wrong this month.")
"""

import pickle
import re
from scipy.sparse import hstack

MODEL_DIR = "/home/claude/FUTURE_ML_02/models/"

STOPWORDS = {
    "i","me","my","we","our","you","your","he","him","she","her","it","its",
    "they","them","their","what","which","who","this","that","these","those",
    "am","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","will","would","shall","should","may","might","must",
    "can","could","a","an","the","and","but","if","or","as","at","by","for",
    "with","about","to","from","in","on","not","no","so","up","out","any",
    "very","just","also","there","then","than","too","of","into","through",
}


def _load_models():
    with open(f"{MODEL_DIR}category_model.pkl", "rb") as f:
        cat_pipe = pickle.load(f)
    with open(f"{MODEL_DIR}priority_model.pkl", "rb") as f:
        pri_bundle = pickle.load(f)
    return cat_pipe, pri_bundle


def _clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


def _cat_feature(cat_label, le, n_classes):
    from scipy.sparse import csr_matrix
    import numpy as np
    enc = le.transform([cat_label])
    mat = np.zeros((1, n_classes))
    mat[0, enc[0]] = 3.0
    return csr_matrix(mat)


# Load once at module level
_cat_pipe, _pri_bundle = _load_models()
_tfidf_pri = _pri_bundle["tfidf"]
_pri_clf   = _pri_bundle["clf"]
_le        = _pri_bundle["le"]
_n_classes = len(_le.classes_)


def predict_ticket(text: str):
    """
    Predict category and priority for a single support ticket.
    
    Parameters
    ----------
    text : str
        Raw ticket text.
    
    Returns
    -------
    (category, priority) : tuple[str, str]
        e.g. ("Billing", "High")
    """
    cleaned = _clean(text)
    cat     = _cat_pipe.predict([cleaned])[0]
    tfidf_v = _tfidf_pri.transform([cleaned])
    cat_v   = _cat_feature(cat, _le, _n_classes)
    aug     = hstack([tfidf_v, cat_v])
    pri     = _pri_clf.predict(aug)[0]
    return cat, pri


def predict_batch(texts):
    """Predict for a list of tickets. Returns list of (category, priority) tuples."""
    return [predict_ticket(t) for t in texts]


# ──────────────────────────────────────────────────────────────
# DEMO when run directly
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_cases = [
        "I was charged twice this month. My refund has not been processed yet.",
        "The app keeps crashing whenever I try to upload a file.",
        "I forgot my password and cannot log in to my account.",
        "Do you offer an annual discount for the premium plan?",
        "The API is returning 500 errors on all requests since the last update.",
        "My account was suspended without any warning or explanation.",
        "Can I use your service if I am located outside the United States?",
        "Please help me download an invoice for my company tax records.",
    ]

    print("\n" + "=" * 72)
    print("  SUPPORT TICKET CLASSIFIER — INFERENCE DEMO")
    print("=" * 72)
    print(f"{'#':<3} {'Ticket':<52} {'Category':<20} {'Priority'}")
    print("-" * 72)

    for i, ticket in enumerate(test_cases, 1):
        cat, pri = predict_ticket(ticket)
        short = (ticket[:49] + "...") if len(ticket) > 52 else ticket
        print(f"{i:<3} {short:<52} {cat:<20} {pri}")

    print("=" * 72 + "\n")
