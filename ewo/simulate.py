"""Score a transfer plan against the demand that actually happened (day-by-day FEFO simulation)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def simulate(batches: pd.DataFrame, actual: np.ndarray, plan: pd.DataFrame | None = None,
             lead_days: int = 2, handling_per_unit: float = 1.5) -> dict:
    """Sell each store's stock FEFO against `actual` demand; return waste, sales and per-store detail.

    Transferred units leave the origin on day 0 and can be sold at the destination from `lead_days`.
    Waste = units still on the shelf when their batch expires inside the horizon.
    """
    horizon = actual.shape[2]
    shelves: dict[tuple[int, int], list[list]] = defaultdict(list)   # (item, store) -> [expiry, qty, from_day, cost]
    moved = defaultdict(int)
    if plan is not None and len(plan):
        for m in plan.itertuples():
            moved[m.batch_id] += int(m.units)
    for b in batches.itertuples():
        q = int(b.qty) - moved.get(b.batch_id, 0)
        if q > 0:
            shelves[(b.item_idx, b.store_idx)].append([int(b.expiry_day), q, 0, float(b.unit_cost)])
    if plan is not None and len(plan):
        for m in plan.itertuples():
            shelves[(m.item_idx, m.to_store)].append([int(m.expiry_day), int(m.units), lead_days, float(m.unit_cost)])

    n_stores = actual.shape[1]
    waste_units = np.zeros(n_stores); waste_value = np.zeros(n_stores); sold = np.zeros(n_stores)
    lost = np.zeros(n_stores)
    waste_by_day = np.zeros(horizon)   # value expiring unsold on each day
    for (i, s), shelf in shelves.items():
        shelf.sort(key=lambda x: x[0])
        demand = actual[i, s]
        for d in range(horizon):
            need = int(demand[d])
            if need:
                for lot in shelf:
                    if lot[1] and lot[2] <= d < lot[0]:
                        take = min(need, lot[1]); lot[1] -= take; need -= take; sold[s] += take
                        if not need:
                            break
                lost[s] += need
        for exp, q, _, cost in shelf:
            if q and exp <= horizon:
                waste_units[s] += q; waste_value[s] += q * cost
                waste_by_day[max(exp - 1, 0)] += q * cost
    transfer_units = int(plan["units"].sum()) if plan is not None and len(plan) else 0
    return {
        "waste_units": float(waste_units.sum()), "waste_value": float(waste_value.sum()),
        "units_sold": float(sold.sum()), "lost_sales_units": float(lost.sum()),
        "transfer_units": transfer_units, "transfer_cost": transfer_units * handling_per_unit,
        "moves": int(len(plan)) if plan is not None else 0,
        "by_store": {"waste_value": waste_value.round(2).tolist(), "units_sold": sold.tolist()},
        "waste_by_day": waste_by_day.round(2).tolist(),
    }
