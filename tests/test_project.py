from src.business import Assumptions, campaign_profit, expected_gain
from src.data import load_data


def test_data_is_clean():
    X, y = load_data()
    assert len(X) == len(y) == 7043
    assert not X.isna().any().any()
    assert set(y) == {0, 1}
    assert "customerID" not in X


def test_expected_gain():
    a = Assumptions(offer_cost=10, success_rate=0.5, margin=1, horizon_months=10)
    assert expected_gain([0.2], [100], a)[0] == 90


def test_campaign_profit():
    a = Assumptions(offer_cost=10, success_rate=0.5, margin=1, horizon_months=10)
    assert campaign_profit([1, 1, 0], [1, 0, 1], [100, 100, 100], a) == 480
