"""
generate_dataset.py
-------------------
Generates a realistic synthetic support ticket dataset for training and evaluation.
Produces ~2000 labeled tickets across 4 categories and 3 priority levels.
"""

import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

# ──────────────────────────────────────────────
# Template sentences per category
# ──────────────────────────────────────────────
TEMPLATES = {
    "Billing": [
        "I was charged twice for my subscription this month and need a refund immediately.",
        "My invoice shows an incorrect amount. Please review my billing statement.",
        "I cancelled my plan but was still charged. Please process a refund.",
        "I need to update my payment method. The current card has expired.",
        "Why was my credit card charged without any notification or receipt?",
        "I cannot access my billing history or download past invoices.",
        "The promo discount was not applied to my latest bill.",
        "I upgraded my plan but was overcharged for the difference.",
        "Please send me a VAT invoice for tax purposes.",
        "I see an unknown charge on my account from last week.",
        "My free trial ended but I was charged before I could cancel.",
        "Can you explain the additional fees on my monthly statement?",
        "I would like to downgrade my subscription and get a partial refund.",
        "My payment failed three times but the amount was deducted from my bank.",
        "I need an itemized breakdown of all charges this quarter.",
    ],
    "Technical Issue": [
        "The application crashes every time I try to upload a file.",
        "I cannot log in to my account. It says invalid credentials but I reset my password.",
        "The dashboard is not loading and shows a blank white screen.",
        "Sync is broken — my data is not updating across devices.",
        "I am getting a 500 internal server error when submitting a form.",
        "The API is returning unexpected null values for valid requests.",
        "Two-factor authentication is not sending verification codes to my phone.",
        "The export feature is generating corrupted or empty files.",
        "The search functionality returns no results even for exact matches.",
        "My browser extension stopped working after the latest update.",
        "I keep getting a session timeout error every 5 minutes.",
        "Notifications are not being delivered to my email or mobile.",
        "The mobile app is extremely slow and freezes on the home screen.",
        "I cannot delete my data — the button is unresponsive.",
        "Integration with third-party service is throwing an authentication error.",
        "The settings page is not saving changes — reverts on refresh.",
        "Video playback is buffering endlessly despite good internet speed.",
        "Webhook events are not being received on my endpoint.",
    ],
    "Account": [
        "I need to change the email address associated with my account.",
        "Please help me recover access to my account. I forgot my password.",
        "I want to delete my account and all associated data permanently.",
        "My account was suspended without any warning or explanation.",
        "How do I transfer my account to another owner or team member?",
        "I need to update my company name and billing address on the account.",
        "Can you merge two accounts that I accidentally created with different emails?",
        "I was locked out of my account after too many failed login attempts.",
        "Please enable or disable two-factor authentication for my account.",
        "I need a copy of all my personal data as required by GDPR.",
        "My profile picture and username were changed without my consent.",
        "I want to add a new admin user to my organization account.",
        "How can I change my subscription plan to a different tier?",
        "I need to close my account before the next billing cycle.",
        "My team member cannot accept the invitation link I sent.",
    ],
    "General Query": [
        "Does your platform integrate with Slack and Microsoft Teams?",
        "What are the differences between the Basic and Pro subscription plans?",
        "How long does it take to process a refund once approved?",
        "Is there a mobile app available for Android users?",
        "Do you offer a student or non-profit discount on subscriptions?",
        "Where can I find the API documentation for developers?",
        "What is your data retention policy for inactive accounts?",
        "Can I use your service in countries outside the United States?",
        "Are there any limitations on the number of users per account?",
        "Is my data encrypted and stored securely on your servers?",
        "How do I export my data if I decide to cancel my subscription?",
        "Do you have a service level agreement for enterprise customers?",
        "What payment methods do you accept for subscriptions?",
        "Can I try the premium features before committing to a paid plan?",
        "How often do you release updates and new features?",
    ],
}

# Priority rules: Billing disputes → High; crashes/lockouts → High; general → Low
PRIORITY_WEIGHTS = {
    "Billing": {"High": 0.45, "Medium": 0.35, "Low": 0.20},
    "Technical Issue": {"High": 0.50, "Medium": 0.35, "Low": 0.15},
    "Account": {"High": 0.35, "Medium": 0.40, "Low": 0.25},
    "General Query": {"High": 0.10, "Medium": 0.30, "Low": 0.60},
}

NOISE_WORDS = [
    "Hi team,", "Hello support,", "Urgent:", "FYI —", "Hi there,",
    "Good morning,", "Hi,", "Dear support,", "To whom it may concern,",
    "Please help.", "Thanks in advance.", "This is very frustrating.",
    "I appreciate your help.", "Looking forward to your response.",
    "This is blocking my work.", "I need this resolved ASAP.",
]


def augment(text):
    """Lightly augment a ticket with greeting/closing noise."""
    prefix = random.choice(NOISE_WORDS) if random.random() > 0.5 else ""
    suffix = random.choice(NOISE_WORDS) if random.random() > 0.6 else ""
    parts = [p for p in [prefix, text, suffix] if p]
    return " ".join(parts)


def generate_tickets(n=2200):
    rows = []
    categories = list(TEMPLATES.keys())
    for _ in range(n):
        cat = random.choice(categories)
        text = random.choice(TEMPLATES[cat])
        text = augment(text)
        weights = PRIORITY_WEIGHTS[cat]
        priority = random.choices(
            list(weights.keys()), weights=list(weights.values())
        )[0]
        rows.append({"ticket_text": text, "category": cat, "priority": priority})

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    df.index.name = "ticket_id"
    return df


if __name__ == "__main__":
    df = generate_tickets(2200)
    df.to_csv("/home/claude/FUTURE_ML_02/data/support_tickets.csv")
    print(f"Dataset saved: {len(df)} tickets")
    print(df["category"].value_counts())
    print(df["priority"].value_counts())
