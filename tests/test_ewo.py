import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ewo import forecast as fc
from ewo.api import app
from ewo.generate import HORIZON_DAYS, generate
from ewo.optimize import PlanConfig, plan_transfers
from ewo.pipeline import run_policy
from ewo.risk import expiry_risk, fefo_sold
from ewo.simulate import simulate


def _batches(rows):
    return pd.DataFrame(rows, columns=["batch_id", "item_idx", "store_idx", "batch_no", "expiry_day", "qty", "unit_cost"])


# ---------------------------------------------------------------- FEFO maths
def test_fefo_closed_form():
    # 5 units expiring day 3 and 5 expiring day 12; cumulative demand 3 by day 3, 12 by day 12
    sold = fefo_sold(np.array([5.0, 5.0]), np.array([[3.0, 12.0]]))
    assert sold.tolist() == [[3.0, 5.0]]


def test_closed_form_matches_daily_simulation():
    rng = np.random.default_rng(0)
    demand = rng.poisson(2.0, size=(1, 1, HORIZON_DAYS))
    batches = _batches([(1, 0, 0, "A", 30, 80, 10.0), (2, 0, 0, "B", 90, 60, 10.0), (3, 0, 0, "C", 60, 40, 10.0)])
    risk = expiry_risk(batches, demand.astype(float), None, HORIZON_DAYS)
    sim = simulate(batches, demand, None, lead_days=0)
    assert risk["exp_waste"].sum() == pytest.approx(sim["waste_units"])


# ---------------------------------------------------------------- simulation
def test_transferred_stock_sells_only_after_arrival():
    demand = np.zeros((1, 2, HORIZON_DAYS), dtype=int)
    demand[0, 1, :5] = 10                    # destination sells 10/day for 5 days only
    batches = _batches([(1, 0, 0, "A", 100, 50, 20.0)])
    plan = pd.DataFrame([{"batch_id": 1, "item_idx": 0, "from_store": 0, "to_store": 1, "units": 50,
                          "expiry_day": 100, "unit_cost": 20.0, "batch_no": "A", "value": 1000.0}])
    out = simulate(batches, demand, plan, lead_days=2)
    assert out["units_sold"] == 30           # days 2, 3, 4 only
    assert out["waste_units"] == 20


# ---------------------------------------------------------------- forecasting
@pytest.fixture(scope="module")
def scenario():
    return generate(seed=1, n_items=120)


def test_seasonal_forecast_beats_naive_on_seasonal_items(scenario):
    sc = scenario
    m = sc.items["seasonal"].to_numpy()
    naive = fc.accuracy(fc.naive_forecast(sc.history, HORIZON_DAYS)[m], sc.future[m])
    seasonal = fc.accuracy(fc.seasonal_forecast(sc.history, sc.history_dates, HORIZON_DAYS)[m], sc.future[m])
    assert seasonal["wape_30d"] < naive["wape_30d"]


# ---------------------------------------------------------------- planning
def test_plan_respects_stock_and_never_ships_to_at_risk_stores(scenario):
    sc = scenario
    f = fc.seasonal_forecast(sc.history, sc.history_dates, HORIZON_DAYS)
    from ewo.risk import dispersion
    risk = expiry_risk(sc.batches, f, dispersion(sc.history), HORIZON_DAYS, sims=100)
    cfg = PlanConfig()
    plan = plan_transfers(risk, f, cfg)
    assert len(plan) > 0
    assert (plan["from_store"] != plan["to_store"]).all()
    shipped = plan.groupby("batch_id")["units"].sum()
    qty = sc.batches.set_index("batch_id")["qty"]
    assert (shipped <= qty.loc[shipped.index]).all()
    risky = risk[risk["exp_waste"] >= cfg.min_units]
    risky_pairs = set(zip(risky["item_idx"], risky["store_idx"]))
    assert not any((i, t) in risky_pairs for i, t in zip(plan["item_idx"], plan["to_store"]))
    assert (plan["value"] >= cfg.min_move_value).all()


def test_plans_reduce_waste(scenario):
    base = run_policy(scenario, "no_action").outcome
    for policy in ("seasonal_plan", "oracle_plan"):
        out = run_policy(scenario, policy, sims=100).outcome
        assert out["waste_value"] < base["waste_value"], policy


# ---------------------------------------------------------------- API
def test_api():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    summary = client.get("/scenarios/5").json()
    assert summary["items"] == 300 and len(summary["stores"]) == 5
    r = client.get("/scenarios/5/plan", params={"sims": 50, "limit": 5}).json()
    assert r["summary"]["waste_with_plan"] < r["summary"]["waste_no_action"]
    assert 0 < len(r["moves"]) <= 5
    assert client.get("/scenarios/5/at-risk", params={"sims": 50, "limit": 3}).status_code == 200
    assert client.get("/scenarios/5/plan", params={"safety": 5}).status_code == 422
