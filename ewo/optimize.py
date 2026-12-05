"""Transfer plan: move stock that will expire unsold to stores that will sell it in time.

For each item, a linear program (scipy HiGHS) chooses x[b, t] = units of at-risk batch b to send
to store t, to maximise the value saved minus handling cost, subject to:
  * a batch sends at most its expected unsold units;
  * a receiving store can only absorb what it will sell before each expiry date: for every expiry
    level E, units arriving that expire by E <= safety * forecast demand at t from arrival to E,
    minus t's own stock expiring by E (sold first under FEFO);
  * stores that are themselves at risk for the item do not receive it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog


@dataclass
class PlanConfig:
    lead_days: int = 2            # transit time; transferred stock is sellable from this day
    safety: float = 1.0           # share of the destination's forecast demand the plan may rely on.
                                  # Swept 0.6-1.5 on the development seed only: savings peak at 1.0-1.1;
                                  # 1.0 = never plan to sell more than the forecast.
    handling_per_unit: float = 1.5
    min_units: float = 1.0        # ignore batches expected to waste less than this
    min_move_value: float = 150.0 # skip moves worth less than this (paperwork costs more)
    min_days_left: int = 10       # don't ship stock that expires this soon after arrival


def plan_transfers(risk: pd.DataFrame, forecast: np.ndarray, cfg: PlanConfig = PlanConfig()) -> pd.DataFrame:
    horizon = forecast.shape[2]
    n_stores = forecast.shape[1]
    moves = []
    cum_fc = np.cumsum(forecast, axis=2)
    for i, g in risk.groupby("item_idx"):
        risky = g[(g["exp_waste"] >= cfg.min_units)
                  & (g["expiry_day"] >= cfg.lead_days + cfg.min_days_left)
                  & (g["unit_cost"] > cfg.handling_per_unit)]
        if risky.empty:
            continue
        risky_stores = set(risky["store_idx"])
        dests = [t for t in range(n_stores) if t not in risky_stores]
        if not dests:
            continue
        b_rows = risky.to_dict("records")
        nb, nd = len(b_rows), len(dests)
        value = np.array([r["unit_cost"] - cfg.handling_per_unit for r in b_rows])
        c = -np.repeat(value, nd)                                    # x ordered as [b0t0, b0t1, ..., b1t0, ...]
        A, rhs = [], []
        for bi, r in enumerate(b_rows):                              # supply limits
            row = np.zeros(nb * nd); row[bi * nd:(bi + 1) * nd] = 1
            A.append(row); rhs.append(min(r["exp_waste"], r["qty"]))
        levels = sorted({r["expiry_day"] for r in b_rows})
        own = g[g["store_idx"].isin(dests)]
        for ti, t in enumerate(dests):                               # nested capacity limits
            own_t = own[own["store_idx"] == t]
            for E in levels:
                last = min(E, horizon) - 1
                demand = cum_fc[i, t, last] - (cum_fc[i, t, cfg.lead_days - 1] if cfg.lead_days > 0 else 0)
                cap = cfg.safety * max(demand, 0) - own_t.loc[own_t["expiry_day"] <= E, "qty"].sum()
                row = np.zeros(nb * nd)
                for bi, r in enumerate(b_rows):
                    if r["expiry_day"] <= E:
                        row[bi * nd + ti] = 1
                A.append(row); rhs.append(max(cap, 0.0))
        res = linprog(c, A_ub=np.array(A), b_ub=np.array(rhs), bounds=(0, None), method="highs")
        if res.status != 0:
            continue
        x = np.floor(res.x + 1e-6).reshape(nb, nd)
        for bi, r in enumerate(b_rows):
            for ti, t in enumerate(dests):
                units = int(x[bi, ti])
                if units > 0 and units * r["unit_cost"] >= cfg.min_move_value:
                    moves.append({"batch_id": r["batch_id"], "item_idx": i, "from_store": r["store_idx"],
                                  "to_store": t, "units": units, "expiry_day": r["expiry_day"],
                                  "unit_cost": r["unit_cost"], "batch_no": r["batch_no"]})
    cols = ["batch_id", "item_idx", "from_store", "to_store", "units", "expiry_day", "unit_cost", "batch_no"]
    plan = pd.DataFrame(moves, columns=cols)
    plan["value"] = plan["units"] * plan["unit_cost"]
    return plan
