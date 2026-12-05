"""Forecast -> expiry risk -> transfer plan -> scored outcome, for one scenario and one policy."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import forecast as fc
from .generate import HORIZON_DAYS, Scenario
from .optimize import PlanConfig, plan_transfers
from .risk import dispersion, expiry_risk
from .simulate import simulate

POLICIES = {
    "no_action": "Sell where it is (FEFO), no transfers",
    "naive_plan": "Transfer plan from a 28-day average forecast",
    "seasonal_plan": "Transfer plan from the weekday + seasonal forecast",
    "oracle_plan": "Transfer plan with perfect knowledge of future demand (upper bound)",
}


@dataclass
class PolicyResult:
    policy: str
    forecast: np.ndarray | None
    risk: pd.DataFrame | None
    plan: pd.DataFrame
    outcome: dict


def make_forecast(sc: Scenario, kind: str) -> np.ndarray:
    if kind == "naive":
        return fc.naive_forecast(sc.history, HORIZON_DAYS)
    if kind == "seasonal":
        return fc.seasonal_forecast(sc.history, sc.history_dates, HORIZON_DAYS)
    if kind == "oracle":
        return sc.future.astype(float)
    raise ValueError(kind)


def run_policy(sc: Scenario, policy: str, cfg: PlanConfig = PlanConfig(), sims: int = 300) -> PolicyResult:
    empty = pd.DataFrame(columns=["batch_id", "item_idx", "from_store", "to_store", "units", "expiry_day",
                                  "unit_cost", "batch_no", "value"])
    if policy == "no_action":
        return PolicyResult(policy, None, None, empty, simulate(sc.batches, sc.future, None))
    kind = policy.split("_")[0]
    f = make_forecast(sc, kind)
    k = None if kind == "oracle" else dispersion(sc.history)
    risk = expiry_risk(sc.batches, f, k, HORIZON_DAYS, sims=sims)
    plan = plan_transfers(risk, f, cfg)
    outcome = simulate(sc.batches, sc.future, plan, cfg.lead_days, cfg.handling_per_unit)
    return PolicyResult(policy, f, risk, plan, outcome)


def savings(base: dict, policy: dict) -> dict:
    saved = base["waste_value"] - policy["waste_value"]
    return {"waste_value_saved": round(saved, 2), "net_savings": round(saved - policy["transfer_cost"], 2),
            "waste_reduction": round(saved / base["waste_value"], 4) if base["waste_value"] else 0.0,
            "extra_units_sold": policy["units_sold"] - base["units_sold"]}
