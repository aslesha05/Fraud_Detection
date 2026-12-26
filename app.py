import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from fraud_rules import (HIGH_SCORE, TYPES, after_payment_check, apply_link_rule, apply_payment_rule,
                         build_features, check_inputs, final_decision, is_linked_pair, load_saved_model,
                         result_summary, risk_level, risk_reasons)

# set_page_config must be the first Streamlit command
st.set_page_config(
    page_title="Mobile Transaction Fraud Detection",
    page_icon=":material/shield:",
    layout="centered",
)

# ----------------------------------------------------------------
# ENVIRONMENT VARIABLES (.env next to app.py is optional)
# ----------------------------------------------------------------

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

# ----------------------------------------------------------------
# OPTIONAL AI ASSISTANTS
# ----------------------------------------------------------------

try:
    import anthropic
except ImportError:
    anthropic = None

try:
    import groq
except ImportError:
    groq = None

# ----------------------------------------------------------------
# MODEL LOADING
# ----------------------------------------------------------------

model_path = Path(__file__).parent / "fraud_model.joblib"

if not model_path.exists():
    st.error(
        f"Model file not found: {model_path}. "
        "Run all cells of fraud_detection_v3.ipynb first."
    )
    st.stop()

@st.cache_resource
def get_model():
    return load_saved_model(model_path)


model, features, threshold = get_model()
types = TYPES

GROQ_PREFERRED = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

# Exclude voice, safety and non-chat models
NOT_CHAT = ("whisper", "orpheus", "guard", "safeguard", "tts", "compound")

# ----------------------------------------------------------------
# AI SYSTEM PROMPT
# ----------------------------------------------------------------

SYSTEM_PROMPT = """
You support a fraud analyst reviewing one or more transactions that have
already been assessed by a machine learning model and business rules.

How to answer:
- Use a professional, neutral tone and plain English, under 120 words.
- When asked why or how, cover: the outcome, the main reason, any
  limitation that matters, and the recommended action.
- Begin with the factor that decided the outcome.
- State whether the outcome came from the model score or from a rule.
- Write "may indicate" or "is consistent with". Never state that fraud
  has occurred, and never call a transaction safe.

Rules:
- Use only the case facts below. If something is not there, say that the
  information is not available. Do not invent numbers or reasons.
- You explain the decision. You do not make it or change it.
- Call the score a "risk score", not a probability of fraud.
- "Manual review required" comes from a rule: any transaction except a
  deposit that takes 90% to 100% of the sender's balance, or a transfer
  or cash-out where both accounts show a zero balance, or a risk score
  from 50% to under 80%.
- "Fraud alert" means the risk score is 80% or more, or a transfer did
  not reach its receiver.
- risk_level comes from the final decision, not only the score. A low
  score can still be Medium when a rule asks for a check.
- "Balance check required" comes from a rule: the amount is above the
  sender's recorded balance. It is not a fraud alert.
- linked_pair is true when a transfer and a cash-out have the same amount
  in the same time step. This rule sends both to manual review unless the
  risk is already higher. The accounts are not matched, so call it a
  possible link, not a proven one.
- time_step is the hour of the transaction. It is used only for the link
  check and never changes the risk score.
- sender_balance_before is the balance BEFORE the transaction. Use
  sender_balance_left_after for what remains.
- after_payment_check compares the receiver's balance before and after.
  "Receiver not credited" means the money did not arrive. This rule can
  raise the outcome even when the risk score is low. A failed or delayed
  payment can look the same.
- The model was trained on simulated data. Say so if asked about
  reliability.
- Do not give dataset sizes, fraud counts or fraud rates.
- Amounts have no currency in the facts, so do not add a currency symbol.
"""

# ----------------------------------------------------------------
# API KEY MANAGEMENT
# ----------------------------------------------------------------


def get_key(name):
    """Read an API key from environment variables (including .env) or Streamlit secrets."""
    key = os.environ.get(name)
    if key:
        return key
    try:
        return st.secrets.get(name, None)
    except Exception:          # no secrets file at all
        return None


def assistant_ready():
    """Check whether an optional AI assistant is configured."""
    return bool(
        (groq and get_key("GROQ_API_KEY"))
        or (anthropic and get_key("ANTHROPIC_API_KEY"))
    )


# ----------------------------------------------------------------
# GROQ CHAT MODEL
# ----------------------------------------------------------------


def groq_chat(client, model_name, messages):
    """Send messages to the selected Groq chat model."""
    reply = client.chat.completions.create(
        model=model_name,
        max_tokens=1500,
        messages=messages,
    )
    return reply.choices[0].message.content


# ----------------------------------------------------------------
# ASK AI ASSISTANT
# ----------------------------------------------------------------


def ask_assistant(question, history, case):
    """Explain the assessed transaction using Groq or Claude.
    Returns the answer text, or None if no assistant is set up."""

    system = (
        SYSTEM_PROMPT
        + "\n\nCASE FACTS (JSON):\n"
        + json.dumps(case, indent=2)
    )
    messages = history + [{"role": "user", "content": question}]

    # ---- Groq (preferred when its key is set)
    if groq and get_key("GROQ_API_KEY"):
        client = groq.Groq(api_key=get_key("GROQ_API_KEY"))
        full_messages = [{"role": "system", "content": system}] + messages

        # Model priority: environment variable, previously working model, first preferred model
        model_name = (
            os.environ.get("GROQ_MODEL")
            or st.session_state.get("groq_model")
            or GROQ_PREFERRED[0]
        )

        try:
            answer = groq_chat(client, model_name, full_messages)

        except Exception as error:
            # Only a missing model is fixed here. Bad keys, limits and network errors are reported.
            if type(error).__name__ != "NotFoundError":
                raise

            # Groq retires models often, so ask which ones exist right now and pick one
            available_models = [
                item.id
                for item in client.models.list().data
                if not any(excluded in item.id.lower() for excluded in NOT_CHAT)
            ]
            model_name = next(
                (m for m in GROQ_PREFERRED if m in available_models),
                available_models[0] if available_models else None,
            )
            if model_name is None:
                raise RuntimeError(
                    "No suitable Groq chat models are available for this API key."
                ) from error

            answer = groq_chat(client, model_name, full_messages)

        st.session_state["groq_model"] = model_name   # remember the working model
        return answer or "The model returned an empty answer. Please ask again."

    # ---- Claude fallback
    if anthropic and get_key("ANTHROPIC_API_KEY"):
        client = anthropic.Anthropic(api_key=get_key("ANTHROPIC_API_KEY"))
        reply = client.messages.create(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5"),
            max_tokens=400,
            system=system,
            messages=messages,
        )
        return reply.content[0].text

    return None


# ----------------------------------------------------------------
# STREAMLIT APPLICATION
# ----------------------------------------------------------------

st.title("Mobile Transaction Fraud Detection")
st.write("Enter one or more transactions, or load them from the Excel sheet, to check whether they are fraud.")

# Starting values of the form
START = {"step": 1, "amount": 50000.0, "old_org": 50000.0, "old_dest": 0.0, "name_dest": "C123"}
st.session_state.setdefault("kinds", ["TRANSFER"])

# Rows after the last row of the sheet, up to this number, are new rows that the user fills in
NEW_ROW_LIMIT = 11160


@st.cache_data
def load_sheet():
    """The project dataset, or None if the file is not in the folder."""
    path = Path(__file__).parent / "Fraud_Analysis_Dataset.csv"
    return pd.read_csv(path) if path.exists() else None


def load_row():
    """Copy a row of the sheet into the form. Excel row 1 is the header, so row 2 is the first transaction.
    If a transfer and a cash-out share the same amount and time step, both are loaded."""
    data = load_sheet()
    last_row = len(data) + 1
    row_number = st.session_state["row_number"]
    if not 2 <= row_number <= NEW_ROW_LIMIT:
        return      # the page already shows a message
    if row_number > last_row:
        # A new row: empty the form so that the user can type every value. Nothing is saved to the sheet.
        for kind in types:
            for name, value in {**START, "amount": 0.0, "old_org": 0.0, "name_dest": ""}.items():
                st.session_state[f"{name}_{kind}"] = value
            st.session_state[f"after_{kind}"] = None
        st.session_state["loaded"] = {}
        return
    first = data.iloc[row_number - 2]
    found = [first]
    other = {"TRANSFER": "CASH_OUT", "CASH_OUT": "TRANSFER"}.get(first["type"])
    match = data[(data["type"] == other) & (data["step"] == first["step"]) & (data["amount"] == first["amount"])]
    if len(match):
        found.append(match.iloc[0])
    found.sort(key=lambda row: row.name)

    st.session_state["kinds"] = [row["type"] for row in found]
    st.session_state["loaded"] = {}
    for row in found:
        kind = row["type"]
        values = (int(row["step"]), float(row["amount"]), float(row["oldbalanceOrg"]),
                  float(row["oldbalanceDest"]), row["nameDest"])
        for name, value in zip(START, values):
            st.session_state[f"{name}_{kind}"] = value
        # Used only by the after-payment check, never by the model
        st.session_state[f"after_{kind}"] = float(row["newbalanceDest"])
        # The label is kept aside. It is never given to the model.
        st.session_state["loaded"][kind] = {"row": row.name + 2, "inputs": values,
                                            "label": "Fraud" if row["isFraud"] == 1 else "Not fraud"}


def transaction_form(kind):
    """The input boxes of one transaction. Returns its values."""
    for name, value in START.items():
        st.session_state.setdefault(f"{name}_{kind}", "M123" if (name, kind) == ("name_dest", "PAYMENT") else value)
    with st.container(border=True):
        st.markdown(f"**{kind}**")
        step = st.number_input("Time step (hour)", min_value=1, step=1, key=f"step_{kind}")
        amount = st.number_input("Amount", min_value=0.0, format="%.2f", key=f"amount_{kind}")
        old_org = st.number_input("Sender balance before transaction", min_value=0.0, format="%.2f", key=f"old_org_{kind}")
        old_dest = st.number_input("Receiver balance before transaction", min_value=0.0, format="%.2f", key=f"old_dest_{kind}")
        name_dest = st.text_input("Receiver ID (M for merchants)", key=f"name_dest_{kind}").strip().upper()
        if kind in ("TRANSFER", "CASH_OUT"):
            st.number_input("Receiver balance after transaction (optional)", min_value=0.0, value=None, format="%.2f",
                            key=f"after_{kind}", placeholder="Fill in after the payment")
    return step, amount, old_org, old_dest, name_dest


sheet = load_sheet()
if sheet is not None:
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    left.number_input("Excel row number (optional)", value=122, step=1,
                      key="row_number")
    right.button("Load row", on_click=load_row, width="stretch")
    row_number, last_row = st.session_state["row_number"], len(sheet) + 1
    if not 2 <= row_number <= NEW_ROW_LIMIT:
        st.error(f"Row {row_number} cannot be used. Enter 2 to {last_row} for a row in the sheet, "
                 f"or {last_row + 1} to {NEW_ROW_LIMIT} for a new row. Nothing was loaded.")
    elif row_number > last_row:
        st.info(f"**Row {row_number} is a new row.** Select Load row to empty the form, choose the type, then enter "
                "every value yourself. The row is checked but not saved to the sheet.")

kinds = st.multiselect("Transaction types (choose one or more)", types, key="kinds")
if not kinds:
    st.info("Choose at least one transaction type.")
    st.stop()

# Two boxes side by side, more go to the next line
inputs = {}
for start in range(0, len(kinds), 2):
    pair = kinds[start:start + 2]
    for place, kind in zip(st.columns(len(pair)), pair):
        with place:
            inputs[kind] = transaction_form(kind)

st.caption("The time step is used only to check whether a transfer and a cash-out are linked. "
           "It does not change the risk score.")

# Clear the old result as soon as any input changes
entered = {kind: (values, st.session_state.get(f"after_{kind}")) for kind, values in inputs.items()}
if st.session_state.get("entered") != entered:
    st.session_state["entered"] = entered
    st.session_state.pop("cases", None)

# ----------------------------------------------------------------
# CHECK TRANSACTIONS
# ----------------------------------------------------------------


def payment_check(case):
    """Compare the receiver's balance before and after. Returns None if the balance after was not entered."""
    kind, after = case["transaction_type"], st.session_state.get(f"after_{case['transaction_type']}")
    if kind not in ("TRANSFER", "CASH_OUT") or after is None or "risk_score" not in case:
        return None
    return after_payment_check(kind, case["amount"], case["sender_balance_before"], case["sender_balance_left_after"],
                               case["receiver_balance_before"], after)


def check(kind, step, amount, old_org, old_dest, name_dest, linked):
    """Assess one transaction. The receiver ID is not kept, so it is never shared with the AI."""
    case = {
        "transaction_type": kind,
        "time_step": step,
        "amount": amount,
        "sender_balance_before": old_org,
        "receiver_balance_before": old_dest,
        "receiver_is_merchant": name_dest.startswith("M"),
    }

    # Rules that apply before the model (see fraud_rules.py)
    early = check_inputs(kind, amount, old_org)
    if not name_dest:
        early = ("warning", "Invalid input: enter a receiver ID.")
    if early:
        case.update(level=early[0], decision=early[1])
        return case

    # Keep exactly the feature order used during training. The time step is not a feature.
    data = pd.DataFrame([build_features(kind, amount, old_org, old_dest, name_dest)])[features]
    prob = float(model.predict_proba(data)[0, 1])
    level, decision = final_decision(kind, amount, old_org, prob, threshold, old_dest)
    reason = result_summary(kind, amount, old_org, prob, threshold, old_dest)
    if linked and kind in ("TRANSFER", "CASH_OUT"):
        level, decision, reason = apply_link_rule(level, decision, reason)

    case.update(
        level=level,
        decision=decision,
        risk_level=risk_level(level),
        risk_score=prob,
        risk_score_text=f"{prob:.2%}",
        review_threshold=float(threshold),
        alert_threshold=HIGH_SCORE,
        reason=reason,
        sender_balance_left_after=round(old_org - amount, 2),
        risk_factors=risk_reasons(kind, amount, old_org, old_dest, name_dest),
    )

    # After the payment: if the receiver got nothing, raise the answer. The risk score stays the same.
    result = payment_check(case)
    if result:
        case["after_payment_check"] = result[1]
        level, decision, reason = apply_payment_rule(kind, level, decision, reason, result[1], amount)
        case.update(level=level, decision=decision, reason=reason, risk_level=risk_level(level))
    return case


if st.button("Check transactions" if len(kinds) > 1 else "Check transaction", type="primary"):
    linked = is_linked_pair([(kind, values[0], values[1]) for kind, values in inputs.items()])
    st.session_state["linked"] = linked
    st.session_state["cases"] = [check(kind, *values, linked) for kind, values in inputs.items()]
    st.session_state["chat"] = []


# ----------------------------------------------------------------
# DISPLAY RESULT
# ----------------------------------------------------------------

# Decision level -> icon
ICONS = {
    "error": ":material/gpp_maybe:",
    "warning": ":material/manage_search:",
    "success": ":material/verified_user:",
    "info": ":material/info:",
}

# Outcome -> plain answer shown in large letters
ANSWERS = {
    "Fraud alert": "Fraud",
    "Manual review required": "Suspicious",
    "Balance check required": "Not fraud, but check the balance",
    "No fraud alert": "Not fraud",
}


def answer_of(case):
    outcome = case["decision"].split(": ")[0]
    return ANSWERS.get(outcome, outcome)


def show_result(case):
    """The full result of one transaction."""
    action = case["decision"].partition(": ")[2]
    getattr(st, case["level"])(f"### {answer_of(case)}\n{action[:1].upper()}{action[1:]}", icon=ICONS[case["level"]])

    if "risk_score" not in case:
        return
    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)
    col1.metric("Risk level", case["risk_level"], border=True)
    col2.metric("Risk score before payment", case["risk_score_text"], border=True)
    col3.metric("Alert threshold", f"{case['alert_threshold']:.0%}", border=True)
    after = case["sender_balance_left_after"]
    col4.metric("Sender balance after", f"{after:,.2f}" if after >= 0 else "Insufficient", border=True)

    st.markdown(f"**Reason:** {case['reason']}")
    if case["receiver_is_merchant"] != (case["transaction_type"] == "PAYMENT"):
        st.caption("The receiver type is unusual for this transaction type, so the score is less reliable.")

    # Compare with the sheet, but only if the loaded row was not edited
    loaded = st.session_state.get("loaded", {}).get(case["transaction_type"])
    if loaded and loaded["inputs"] == inputs[case["transaction_type"]]:
        flagged = case["level"] in ("error", "warning")
        agrees = flagged == (loaded["label"] == "Fraud")
        st.markdown(f"**Excel row {loaded['row']} is labelled:** {loaded['label']}. "
                    + ("The app agrees." if agrees else "The app's answer is different."))


def show_payment_checks(cases):
    """Did the money reach each receiver? This is separate from the risk score."""
    found = [(case, payment_check(case)) for case in cases if payment_check(case)]
    if not found:
        return
    st.subheader("After-payment check")
    by_type = {case["transaction_type"]: (case, result[1]) for case, result in found}
    if st.session_state["linked"] and len(by_type) == 2 and by_type["TRANSFER"][1] == "Receiver not credited":
        cash_out, outcome = by_type["CASH_OUT"]
        if st.session_state["after_CASH_OUT"] > cash_out["receiver_balance_before"]:
            detail = ("the same amount was added to the cash-out receiver" if outcome == "Balances match"
                      else "the cash-out receiver's balance went up")
            st.error(f"### Money may have gone to another account\nThe transfer receiver got nothing, but {detail} "
                     "in the same hour.", icon=":material/alt_route:")
    for case, (level, outcome, text) in found:
        after = st.session_state[f"after_{case['transaction_type']}"]
        getattr(st, level)(f"**{case['transaction_type']}: {outcome}.** Receiver balance: "
                           f"{case['receiver_balance_before']:,.2f} \u2192 {after:,.2f}. {text}")
    st.caption("This check compares balances after the payment. It can raise the answer above, but it never changes "
               "the risk score.")


cases = st.session_state.get("cases")

if cases:

    st.subheader("Assessment")

    if len(cases) == 1:
        show_result(cases[0])
    else:
        if st.session_state["linked"]:
            st.warning("**Possible link found.** The transfer and the cash-out have the same amount in the same "
                       "time step.", icon=":material/link:")
        elif {"TRANSFER", "CASH_OUT"} <= set(inputs):
            st.info("**No link found.** The transfer and the cash-out differ in amount or time step.",
                    icon=":material/link_off:")
        st.table(pd.DataFrame([{"Type": case["transaction_type"], "Time step": case["time_step"],
                                "Amount": f"{case['amount']:,.2f}", "Risk score": case.get("risk_score_text", "-"),
                                "Answer": answer_of(case)} for case in cases]).set_index("Type"))
        for tab, case in zip(st.tabs([case["transaction_type"] for case in cases]), cases):
            with tab:
                show_result(case)

    show_payment_checks(cases)

    # ------------------------------------------------------------
    # OPTIONAL ANALYST ASSISTANT
    # ------------------------------------------------------------

    st.subheader("Analyst assistant")

    if not assistant_ready():
        st.caption("Not connected. To turn it on, set GROQ_API_KEY or ANTHROPIC_API_KEY and install "
                   "the groq or anthropic package. See README.")
        st.stop()

    st.caption(
        "Explains the assessment. It does not make or change the decision. The transaction type, time step, amount, "
        "both balances and the result are sent to the AI service. The receiver ID is not."
    )

    # Do not send the internal display level to the AI
    shared = {
        "linked_pair": st.session_state["linked"],
        "transactions": [{key: value for key, value in case.items() if key != "level"} for case in cases],
    }

    # Display the conversation so far
    for msg in st.session_state["chat"]:
        st.chat_message(msg["role"]).write(msg["content"])

    question = st.chat_input("Ask, for example: Why did this transaction receive this outcome?")

    if question:
        st.chat_message("user").write(question)

        try:
            answer = ask_assistant(question, st.session_state["chat"], shared)

        except Exception as error:      # network, key or quota problems
            answer = None
            st.warning(
                "The assistant could not answer "
                f"({type(error).__name__}). "
                "The fraud check above still works."
            )

        if answer:
            st.chat_message("assistant").write(answer)
            st.session_state["chat"] += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]