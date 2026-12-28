"""Turn churn probabilities into retention decisions."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Assumptions:
    """Illustrative values, not from the dataset. Replace with real ones."""
    offer_cost: float = 50.0      # cost of one retention offer
    success_rate: float = 0.30    # share of would-be churners the offer keeps
    margin: float = 0.70          # gross margin on monthly charges
    horizon_months: int = 12      # months of revenue a saved customer brings


def saved_value(monthly, a: Assumptions):
    return np.asarray(monthly) * a.margin * a.horizon_months


def expected_gain(prob, monthly, a: Assumptions):
    """Expected profit from sending each customer an offer."""
    return np.asarray(prob) * a.success_rate * saved_value(monthly, a) - a.offer_cost


def campaign_profit(targeted, churned, monthly, a: Assumptions) -> float:
    """Profit of a campaign, scored against what customers actually did."""
    targeted = np.asarray(targeted, dtype=bool)
    saved = np.asarray(churned) * a.success_rate * saved_value(monthly, a)
    return float((saved[targeted] - a.offer_cost).sum())


def compare_strategies(prob, churned, monthly, a: Assumptions) -> dict:
    n = len(prob)
    strategies = {
        "Contact nobody": np.zeros(n, bool),
        "Contact everyone": np.ones(n, bool),
        "Probability >= 0.5": np.asarray(prob) >= 0.5,
        "Value-aware (expected gain > 0)": expected_gain(prob, monthly, a) > 0,
    }
    return {
        name: {"contacted": int(mask.sum()),
               "profit": round(campaign_profit(mask, churned, monthly, a), 2)}
        for name, mask in strategies.items()
    }
