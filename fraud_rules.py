"""Rules, features and plain-language explanations used by app.py and test_rules.py."""
import joblib
from xgboost import XGBClassifier

# ----------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------

TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

# Any transaction except a deposit that takes this share of the sender's balance (or more) is sent to a person.
REVIEW_SHARE = 0.90

# Risk levels by score:  Low = below 50%,  Medium = 50% to under 80%,  High = 80% or more.
# The 50% line is the model threshold saved by the notebook. This is the line for a fraud alert.
HIGH_SCORE = 0.80


# ----------------------------------------------------------------
# FORMATTING HELPERS
# ----------------------------------------------------------------

def _pct(value):
    """Percent with up to 3 decimals, never rounded up to 100% (so 99.998% stays 99.998%)."""
    if value >= 1:
        return f"{value * 100:.0f}%"
    value = min(value * 100, 99.999)
    return f"{value:.3f}".rstrip("0").rstrip(".") + "%"


# ----------------------------------------------------------------
# MODEL AND FEATURES
# ----------------------------------------------------------------

def load_saved_model(path):
    """Load the model saved by the notebook. Returns (model, feature_names, threshold)."""
    saved = joblib.load(path)
    if "model_json" in saved:
        model = XGBClassifier()
        model.load_model(bytearray(saved["model_json"]))
    else:
        model = saved["model"]
    return model, saved["features"], saved["threshold"]


def build_features(kind, amount, old_org, old_dest, name_dest):
    """The same columns the notebook builds (all known before the transaction happens)."""
    row = {
        "amount": amount,
        "oldbalanceorg": old_org,
        "oldbalancedest": old_dest,
        "is_merchant_dest": int(name_dest.startswith("M")),
        "amount_to_balance": amount / (old_org + 1),
        "empties_account": int(old_org > 0 and amount >= old_org),
        "zero_dest_balance": int(old_dest == 0),
    }
    for t in TYPES[1:]:          # CASH_IN is the reference type (all zeros)
        row[f"type_{t}"] = int(kind == t)
    return row


# ----------------------------------------------------------------
# DECISION RULES
# Every decision is written as "Outcome: recommended action".
# ----------------------------------------------------------------

def check_inputs(kind, amount, old_org):
    """Rules applied BEFORE the model.
    Returns (level, decision) if the model should not score this case, otherwise None."""
    if amount <= 0:
        return "warning", "Invalid input: enter an amount above zero."
    if kind == "CASH_IN":
        return "info", "Not scored: deposits are outside the scope of this model. Apply standard deposit controls."
    return None


def _needs_review(kind, amount, old_org):
    return (kind != "CASH_IN" and old_org > 0
            and REVIEW_SHARE * old_org <= amount <= old_org)


def _both_zero(kind, amount, old_org, old_dest):
    """A transfer or cash-out where the sender and the receiver both show a zero balance."""
    return kind in ("TRANSFER", "CASH_OUT") and amount > 0 and old_org == 0 and old_dest == 0


def final_decision(kind, amount, old_org, prob, threshold, old_dest=None):
    """Combine the model score with the business rules. Returns (level, decision).
    threshold = the score where Medium risk starts (saved with the model)."""
    if prob >= HIGH_SCORE:
        return "error", "Fraud alert: hold the transaction and refer it to a fraud analyst."
    if prob >= threshold:
        return "warning", "Manual review required: a fraud analyst should check the transaction before release."
    if _needs_review(kind, amount, old_org):
        return "warning", "Manual review required: confirm the transaction with the account holder before release."
    if _both_zero(kind, amount, old_org, old_dest):
        return "warning", "Manual review required: verify both accounts before release."
    if amount > old_org:
        return "info", "Balance check required: verify the sender's available balance before processing."
    return "success", "No fraud alert: process under standard controls."


def risk_level(level):
    """Low, Medium or High, taken from the final decision so the label never contradicts it."""
    return {"error": "High", "warning": "Medium", "info": "Medium", "success": "Low"}[level]


# ----------------------------------------------------------------
# REASONING (used in the assessment and by the analyst assistant)
# ----------------------------------------------------------------

def result_summary(kind, amount, old_org, prob, threshold, old_dest=None):
    """The reason for the decision, in wording suitable for a case record."""
    score = f"The risk score of {prob:.2%}"
    limit = f"the {threshold:.0%} review threshold"
    left = old_org - amount

    if prob >= HIGH_SCORE:
        if amount == old_org:
            reason = ("The transaction would withdraw the sender's entire balance. Full account depletion is a "
                      "common indicator of account-takeover fraud.")
        else:
            reason = ("The combination of transaction type, amount and account balances resembles transactions "
                      "previously identified as fraud.")
        return f"{reason} {score} is in the high range ({HIGH_SCORE:.0%} or more)."

    if prob >= threshold:
        return (f"{score} is in the medium range ({threshold:.0%} to under {HIGH_SCORE:.0%}). The transaction shares "
                f"characteristics with known fraud, but the evidence is not strong enough for a fraud alert.")

    if _needs_review(kind, amount, old_org):
        return (f"The transaction would withdraw {_pct(amount / old_org)} of the sender's balance, leaving {left:,.2f}. "
                f"Near-total account depletion can indicate account takeover. {score} is below {limit}, but the model "
                f"is less sensitive to partial withdrawals, so the review rule applies.")

    if _both_zero(kind, amount, old_org, old_dest):
        return (f"Both the sender and the receiver show a recorded balance of zero, although {amount:,.2f} is being moved. "
                f"This is inconsistent and may indicate a pass-through account or missing records. {score} is below "
                f"{limit}, but the model is less reliable for zero-balance senders, so the review rule applies.")

    if amount > old_org:
        return (f"The amount exceeds the sender's recorded balance by {-left:,.2f}. This may reflect a delayed or "
                f"incomplete balance record, or an attempt to overdraw the account. {score} is below {limit}, "
                f"so no fraud alert was raised.")

    return (f"The transaction would withdraw {_pct(amount / old_org)} of the sender's balance, which is below the "
            f"{REVIEW_SHARE:.0%} review limit. {score} is below {limit}. The absence of an alert does not confirm "
            f"that the transaction is legitimate.")


def risk_reasons(kind, amount, old_org, old_dest, name_dest):
    """Risk factors for the analyst assistant (plain facts, no dataset numbers)."""
    reasons = []
    is_move = kind in ("TRANSFER", "CASH_OUT")

    # 1. account depletion or balance shortfall
    if amount > old_org:
        reasons.append("Data concern: the amount exceeds the sender's recorded balance. The record may be delayed or "
                       "incomplete, or this may be an attempt to overdraw the account.")
    else:
        share = amount / old_org
        if share >= 1:
            reasons.append("Risk indicator: the transaction withdraws the entire balance. Full account depletion is a "
                           "common indicator of account-takeover fraud.")
        elif share >= REVIEW_SHARE:
            reasons.append(f"Risk indicator: the transaction withdraws {_pct(share)} of the balance. Near-total "
                           f"depletion can indicate account takeover.")
        else:
            reasons.append(f"Neutral: the transaction withdraws {_pct(share)} of the balance, below the "
                           f"{REVIEW_SHARE:.0%} review limit.")
        if 0.5 <= share < 1:
            reasons.append("Model limitation: the model is less sensitive to partial withdrawals, so a low score "
                           "is weaker evidence here.")

    # 2. transaction type
    if is_move:
        reasons.append("Risk indicator: transfers and cash-outs are the main channels for moving stolen funds.")
    else:
        reasons.append("Model limitation: the model had no confirmed fraud examples for this transaction type, "
                       "so the score is indicative only.")

    # 3. sender and receiver accounts
    if old_org == 0:
        reasons.append("Model limitation: the model is less reliable when the sender's recorded balance is zero.")
    if is_move and old_dest == 0:
        reasons.append("Risk indicator: the receiving account had a zero balance, which can be consistent with a new "
                       "or pass-through (mule) account. It is not evidence of fraud on its own.")
    if name_dest.startswith("M") != (kind == "PAYMENT"):
        reasons.append("Data concern: the receiver type is unusual for this transaction type, so the score is "
                       "less reliable.")

    return reasons


# ----------------------------------------------------------------
# AFTER-PAYMENT CHECK (compares closing balances; never used by the model)
# ----------------------------------------------------------------

def after_payment_check(kind, amount, old_org, new_org, old_dest, new_dest):
    """Check a completed transaction. Returns (level, outcome, reason).
    Closing balances exist only after the payment, so this must not influence the risk score."""
    if kind not in ("TRANSFER", "CASH_OUT"):
        return "info", "Not checked", "This check covers transfers and cash-outs only."

    if abs(new_dest - old_dest) < 0.01:
        return ("error", "Receiver not credited",
                f"The receiver's balance did not change, although {amount:,.2f} was sent. Trace the payment and hold "
                f"any related withdrawal until it is explained.")
    if amount > old_org:
        return ("warning", "Sender balance too low",
                f"The payment of {amount:,.2f} was larger than the sender's balance of {old_org:,.2f}. Confirm the "
                f"source of the funds.")
    if abs(old_org - new_org - amount) >= 0.02 or abs(new_dest - old_dest - amount) >= 0.02:
        return ("info", "Balances do not match",
                "At least one balance changed by a different amount. Other transactions in the same period can cause "
                "this, so check the account statement.")
    return "success", "Balances match", "The sender was debited and the receiver was credited by the full amount."


# ----------------------------------------------------------------
# LINKED TRANSACTIONS (a rule; the time step is never used by the model)
# ----------------------------------------------------------------

def is_linked_pair(transactions):
    """True if a TRANSFER and a CASH_OUT have the same amount in the same time step.
    transactions = list of (type, step, amount)."""
    transfers = {(step, round(amount, 2)) for kind, step, amount in transactions if kind == "TRANSFER" and amount > 0}
    cash_outs = {(step, round(amount, 2)) for kind, step, amount in transactions if kind == "CASH_OUT" and amount > 0}
    return bool(transfers & cash_outs)


def apply_link_rule(level, decision, reason):
    """Raise a linked transaction to at least Medium risk. A fraud alert or a review is never lowered."""
    note = ("A transfer and a cash-out of the same amount took place in the same time step. This is consistent with "
            "funds being moved and then withdrawn, but it does not prove that the two are connected.")
    if level in ("success", "info"):
        level, decision = "warning", "Manual review required: check both linked transactions before release."
    return level, decision, f"{reason} {note}"



def apply_payment_rule(kind, level, decision, reason, outcome, amount):
    """Raise the answer if the money never reached the receiver. It never lowers the answer or changes the score."""
    if outcome != "Receiver not credited" or level == "error":
        return level, decision, reason
    note = (f"The receiver's balance did not change, although {amount:,.2f} was sent, so the money may have gone to another "
            f"account. A failed or delayed payment can look the same. This result comes from the after-payment check, "
            f"not from the model score.")
    if kind == "TRANSFER":
        return "error", "Fraud alert: the receiver did not get the money. Trace the payment and hold related withdrawals.", note
    return "warning", "Manual review required: the receiver did not get the money. Trace the payment before closing the case.", note