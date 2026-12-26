# Mobile Transaction Fraud Detection

A machine learning project that finds suspicious mobile money transactions. It includes a full analysis notebook, a trained XGBoost model and a Streamlit app that explains each result in plain language.

## Results

Tested on 2,229 transactions that were not used for training:

| Measure | Result |
| --- | --- |
| Frauds caught (recall) | 226 of 229 (98.69%) |
| Precision | 100% on the test data, 99.45% on average in 5-fold cross-validation |
| Accuracy | 99.87% |
| F1-score | 99.34% |
| ROC-AUC | 0.994 |

**Financial impact:** counting each fraud once, the model stops 114 of 117 test frauds. That is about 147.1 million of 149.8 million in fraud value.

> The data is simulated, so these scores do not show how the model would perform on real payments.

## What the data shows

The dataset has 11,142 transactions, and 1,142 of them (10.25%) are fraud.

- Fraud appears only in **transfers** and **cash-outs**.
- In 97% of frauds, the **full balance** of the sender is taken.
- Most frauds come in **pairs**: a transfer, then a cash-out of the same amount in the same hour.
- In 542 of the 558 pairs, the **first receiver's balance does not change**, although the money left the sender.

## How it works

1. **Before the payment**, the model gives a risk score from the type, amount and opening balances.
2. **Business rules** send unusual cases for a manual review or a balance check.
3. **After the payment**, an optional check looks at whether the money reached the receiver.

| Answer in the app | When |
| --- | --- |
| Fraud | The risk score is 80% or more, or a transfer did not reach its receiver |
| Suspicious | The score is 50% to under 80%, or a rule asks for a manual review |
| Not fraud, but check the balance | The amount is above the sender's recorded balance |
| Not fraud | None of the above |

Deposits (CASH_IN) are not scored.

## Project files

| File | Purpose |
| --- | --- |
| `fraud_detection_v3.ipynb` | Analysis, training and evaluation |
| `app.py` | Streamlit app |
| `fraud_rules.py` | Features and rules shared by the notebook and the app |
| `test_rules.py` | Automatic tests |
| `fraud_model.joblib` | Trained model |
| `Fraud_Analysis_Dataset.csv` | Dataset |
| `Fraud_Detection_Final_Report.docx` | Final report |
| `requirements.txt` | Python packages |

## How to run

You need Python 3.12 or 3.13.

```bash
git clone https://github.com/aslesha05/Fraud_Detection.git
cd Fraud_Detection
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To run the tests:

```bash
python -m pytest
```

## Using the app

- **Check a transaction from the dataset:** enter its Excel row number (2 to 11143) and select **Load row**. Try 127 for a fraud pair or 1926 for a genuine transfer.
- **Check a new transaction:** choose the type, enter the amount, balances and receiver ID, then select **Check transaction**.
- **Check whether the money arrived:** fill in *Receiver balance after transaction*.

New transactions are checked but not saved.

## Analyst assistant (optional)

The app can answer questions about a result with the help of an AI service. Create a file named `.env` next to `app.py`:

```
GROQ_API_KEY=your_key_here
```

Never upload this file. The transaction details and the result are sent to the AI service, but the receiver ID is not.

## Method

- **Split:** 80% training and 20% test. Both rows of a fraud pair stay in the same part.
- **Models compared:** Logistic Regression, Decision Tree, Random Forest, SVM, Gradient Boosting and XGBoost, using cross-validation on the training data.
- **Choice:** the top three were almost tied. XGBoost was chosen because it had the highest recall among them.
- **No leakage:** closing balances and the time step are not model inputs.

## Limitations

- Most frauds follow one pattern, so a simple "full balance" rule also catches 222 of the 229 test frauds.
- The model is weaker when the sender's balance is 0. It caught 2 of 5 such frauds in the test.
- It often misses a transfer that takes only part of the balance.
- About 10% of the data is fraud. Real fraud is much rarer, so precision would likely be lower.
- The after-payment check can also flag a payment that failed or was delayed.
- This is a prototype. It is not connected to a live payment system.

## Tools

Python, pandas, scikit-learn, XGBoost, Streamlit, Matplotlib, Seaborn and pytest

## Author

[aslesha05](https://github.com/aslesha05)