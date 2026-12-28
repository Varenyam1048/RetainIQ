# RetainIQ: profit-aware customer churn prediction

Most churn projects stop at "who will leave?". This one asks **"who is worth spending money to keep?"** by combining churn probability with each customer's monthly value and the cost of a retention offer.

## Results (1,409 held-out customers)

Model: gradient boosting, chosen by 5-fold CV on the training set. Test ROC AUC **0.845**, PR AUC **0.657**, Brier **0.136**. Logistic regression scores almost the same (CV 0.846 vs 0.847), so it is a fine choice if you need explainability.

| Strategy | Contacted | Simulated profit |
|---|---|---|
| Contact nobody | 0 | $0 |
| Contact everyone | 1,409 | -$1,868 |
| Probability >= 0.5 | 283 | $22,591 |
| **Value-aware** | **514** | **$28,999** |

**Profit is simulated.** Offer cost ($50), success rate (30%), margin (70%) and horizon (12 months) are assumptions, not data. Change them in the dashboard.

![Calibration](reports/calibration.png)
![Feature importance](reports/importance.png)

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train              # trains, writes models/ and reports/
streamlit run app.py             # dashboard
python -m pytest                 # tests
```

## How it decides

Contact a customer when `p(churn) x success_rate x monthly x margin x months > offer_cost`.

## Limitations

- A single static snapshot, so no time-based validation.
- Assumes every offer works equally well. A real system needs an A/B test and uplift modelling.
- Feature importance shows what the model uses, not what causes churn.

## Data

IBM Telco Customer Churn sample dataset (7,043 rows) from [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d), Apache 2.0 (see `data/LICENSE`).
