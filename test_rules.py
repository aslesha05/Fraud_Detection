"""Run with:  python -m pytest"""
from pathlib import Path

import pandas as pd
import pytest

from fraud_rules import (after_payment_check, apply_link_rule, build_features, check_inputs, final_decision, load_saved_model,
                         is_linked_pair, result_summary, risk_level, risk_reasons)

MODEL_PATH = Path(__file__).parent / "fraud_model.joblib"
THRESHOLD = 0.50


# ---------------- rules applied before the model ----------------
def test_zero_amount_is_rejected():
    level, text = check_inputs("TRANSFER", 0, 50000)
    assert level == "warning" and "Invalid input" in text


def test_deposit_is_not_scored():
    level, text = check_inputs("CASH_IN", 50000, 50000)
    assert level == "info" and "Not scored" in text


def test_other_transactions_go_to_the_model():
    assert check_inputs("TRANSFER", 20000, 50000) is None
    assert check_inputs("TRANSFER", 60000, 50000) is None


# ---------------- final decision ----------------
def decide(kind, amount, balance, prob):
    return final_decision(kind, amount, balance, prob, THRESHOLD)


def test_high_score_raises_a_fraud_alert():
    level, text = decide("TRANSFER", 50000, 50000, 0.99)
    assert level == "error" and text.startswith("Fraud alert")


def test_one_rupee_left_behind_goes_to_review():
    # the model alone gives a low score here, so the rule must catch it
    level, text = decide("TRANSFER", 49999, 50000, 0.05)
    assert level == "warning" and text.startswith("Manual review required")


def test_review_limit_is_exactly_90_percent():
    assert decide("TRANSFER", 45000, 50000, 0.01)[0] == "warning"
    assert decide("TRANSFER", 44999, 50000, 0.01)[0] == "success"


def test_review_rule_covers_every_type_except_deposits():
    for kind in ("TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT"):
        assert decide(kind, 49999, 50000, 0.01)[0] == "warning"


def test_amount_above_balance_needs_a_balance_check():
    for balance in (50000, 0):
        level, text = decide("TRANSFER", 60000, balance, 0.01)
        assert level == "info" and text.startswith("Balance check required")


def test_fraud_alert_wins_over_the_balance_check():
    assert decide("CASH_OUT", 60000, 0, 0.90)[0] == "error"


def test_zero_balance_on_both_sides_goes_to_review():
    for kind in ("TRANSFER", "CASH_OUT"):
        assert final_decision(kind, 60000, 0, 0.01, THRESHOLD, old_dest=0)[0] == "warning"
        assert "recorded balance of zero" in result_summary(kind, 60000, 0, 0.01, THRESHOLD, old_dest=0)
    # payments never record the receiver's balance, so the rule does not apply to them
    assert final_decision("PAYMENT", 60000, 0, 0.01, THRESHOLD, old_dest=0)[0] == "info"
    assert final_decision("CASH_OUT", 60000, 0, 0.01, THRESHOLD, old_dest=500)[0] == "info"


def test_risk_level_ranges():
    def label(prob, amount=20000):
        return risk_level(decide("TRANSFER", amount, 50000, prob)[0])
    assert [label(p) for p in (0, 0.10, 0.4999)] == ["Low"] * 3
    assert [label(p) for p in (0.50, 0.60, 0.7999)] == ["Medium"] * 3
    assert [label(p) for p in (0.80, 1)] == ["High"] * 2
    # rules raise a low score to Medium
    assert label(0.01, amount=47500) == "Medium"
    assert label(0.01, amount=60000) == "Medium"


def test_medium_score_goes_to_manual_review():
    assert decide("TRANSFER", 20000, 50000, 0.60)[1].startswith("Manual review required")
    assert "medium range" in result_summary("TRANSFER", 20000, 50000, 0.60, THRESHOLD)


# ---------------- features ----------------
def test_emptying_the_account_is_marked():
    row = build_features("TRANSFER", 50000, 50000, 0, "C1")
    assert row["empties_account"] == 1 and row["zero_dest_balance"] == 1 and row["type_TRANSFER"] == 1


def test_merchant_receiver_is_detected():
    assert build_features("PAYMENT", 500, 50000, 0, "M123")["is_merchant_dest"] == 1


# ---------------- reason shown in the assessment ----------------
def reason(kind, amount, balance, prob):
    return result_summary(kind, amount, balance, prob, THRESHOLD)


def test_reason_matches_each_decision():
    assert "entire balance" in reason("TRANSFER", 50000, 50000, 0.99)
    assert "review rule applies" in reason("TRANSFER", 49999, 50000, 0.05)
    assert "exceeds the sender's recorded balance by 10,000.00" in reason("TRANSFER", 60000, 50000, 0.01)
    assert "does not confirm" in reason("TRANSFER", 20000, 50000, 0.01)


def test_near_full_withdrawal_is_not_rounded_to_100_percent():
    text = reason("TRANSFER", 49999, 50000, 0.05)
    assert "99.998%" in text and "100%" not in text


# ---------------- risk factors for the assistant ----------------
def factors(*args):
    return " ".join(risk_reasons(*args))


def test_factors_explain_the_main_risk():
    assert "entire balance" in factors("TRANSFER", 50000, 50000, 0, "C1")
    assert "99.998%" in factors("PAYMENT", 49999, 50000, 0, "M1")
    assert "recorded balance" in factors("CASH_OUT", 1000, 0, 0, "C1")


def test_factors_state_the_model_limits():
    assert "partial withdrawals" in factors("TRANSFER", 40000, 50000, 0, "C1")
    assert "no confirmed fraud examples" in factors("PAYMENT", 500, 50000, 0, "M1")
    assert "less reliable" in factors("TRANSFER", 500, 50000, 0, "M1")


def test_wording_never_reveals_dataset_numbers():
    for kind in ("TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT"):
        for amount in (20000, 47500, 50000, 60000):
            text = factors(kind, amount, 50000, 0, "C1") + reason(kind, amount, 50000, 0.01)
            assert "dataset" not in text and "11,142" not in text and "1,142" not in text


# ---------------- after-payment check ----------------
def test_after_payment_check():
    def outcome(*args):
        return after_payment_check(*args)[1]
    assert outcome("TRANSFER", 50000, 50000, 0, 0, 0) == "Receiver not credited"
    assert outcome("TRANSFER", 50000, 0, 0, 0, 50000) == "Sender balance too low"
    assert outcome("CASH_OUT", 20000, 50000, 30000, 1000, 9000) == "Balances do not match"
    assert outcome("CASH_OUT", 20000, 50000, 30000, 1000, 21000) == "Balances match"
    assert outcome("PAYMENT", 500, 50000, 49500, 0, 0) == "Not checked"


# ---------------- linked transactions ----------------
def test_linked_pair_needs_same_amount_and_same_step():
    assert is_linked_pair([("TRANSFER", 11, 2100), ("CASH_OUT", 11, 2100)])
    assert not is_linked_pair([("TRANSFER", 11, 2100), ("CASH_OUT", 12, 2100)])
    assert not is_linked_pair([("TRANSFER", 11, 2100), ("CASH_OUT", 11, 2000)])
    assert not is_linked_pair([("TRANSFER", 11, 2100), ("PAYMENT", 11, 2100)])
    assert not is_linked_pair([("TRANSFER", 11, 2100)])


def test_link_rule_raises_but_never_lowers_the_risk():
    for level in ("success", "info", "warning"):
        assert apply_link_rule(level, "x", "y")[0] == "warning"
    assert apply_link_rule("error", "Fraud alert: x", "y")[:2] == ("error", "Fraud alert: x")


# ---------------- the saved model (skipped if the file is missing) ----------------
needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="fraud_model.joblib not found")


@needs_model
def test_model_accepts_the_app_features():
    model, features, _ = load_saved_model(MODEL_PATH)
    data = pd.DataFrame([build_features("TRANSFER", 50000, 50000, 0, "C1")])[features]
    assert model.predict_proba(data).shape == (1, 2)


@needs_model
def test_emptied_account_transfer_is_flagged():
    model, features, threshold = load_saved_model(MODEL_PATH)
    data = pd.DataFrame([build_features("TRANSFER", 50000, 50000, 0, "C1")])[features]
    assert model.predict_proba(data)[0, 1] >= threshold


@needs_model
def test_small_payment_is_not_flagged():
    model, features, threshold = load_saved_model(MODEL_PATH)
    data = pd.DataFrame([build_features("PAYMENT", 500, 50000, 0, "M1")])[features]
    assert model.predict_proba(data)[0, 1] < threshold

DATA_PATH = Path(__file__).parent / "Fraud_Analysis_Dataset.csv"


@needs_model
@pytest.mark.skipif(not DATA_PATH.exists(), reason="dataset not found")
def test_genuine_transactions_are_rarely_stopped():
    model, features, threshold = load_saved_model(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)
    df = df[(df["isFraud"] == 0) & (df["type"] != "CASH_IN")]
    cols = ["type", "amount", "oldbalanceOrg", "oldbalanceDest", "nameDest"]
    rows = list(df[cols].itertuples(index=False, name=None))
    prob = model.predict_proba(pd.DataFrame([build_features(*r) for r in rows])[features])[:, 1]
    # A balance check is not a fraud alert, so only alerts and manual reviews are counted
    stopped = sum(final_decision(*r[:3], p, threshold, r[3])[0] in ("error", "warning")
                  for r, p in zip(rows, prob))
    assert stopped / len(rows) < 0.02   # the review rule covers payments and debits too