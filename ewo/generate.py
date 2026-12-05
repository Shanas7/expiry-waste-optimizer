"""Synthetic hospital pharmacy network: daily demand per item and store, and the stock on hand.

No real hospital data is used. The generator produces two years of demand split into
*history* (what the forecaster may see) and *future* (the demand that actually happens next,
used only to score plans), plus the batches on hand on the planning day with their expiry dates.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

AS_OF = dt.date(2026, 12, 1)
STORES = ["MAIN PHARMACY STORE", "OP PHARMACY", "IP PHARMACY", "EMERGENCY PHARMACY", "WARD SATELLITE"]
STORE_WEIGHTS = np.array([0.06, 0.38, 0.30, 0.15, 0.11])  # typical share of an item's demand
HISTORY_DAYS = 420
HORIZON_DAYS = 180
WEEKLY = np.array([1.06, 1.07, 1.06, 1.05, 1.06, 0.95, 0.75])  # Mon..Sun

FORMS = {"TAB": ["10 MG", "40 MG", "250 MG", "500 MG", "650 MG"], "CAP": ["20 MG", "500 MG"],
         "SYP": ["60 ML", "100 ML"], "INJ": ["1 ML", "10 ML"], "OINT": ["15 G"], "DROPS": ["10 ML"]}
SYL = (["AL", "BE", "CE", "DO", "FE", "GA", "KO", "LI", "MO", "NO", "PA", "RA", "SE", "TE", "VI", "ZI"],
       ["TRI", "LO", "VA", "NE", "XO", "MA", "PRO", "DA", "LU", "RI"],
       ["ZAL", "PAN", "CET", "MOX", "FEN", "DIN", "ZOL", "CIN", "RIL", "VIR", "SOL", "TONE"])


@dataclass
class Scenario:
    items: pd.DataFrame        # item_id, item_name, unit_cost, seasonal
    stores: list[str]
    history: np.ndarray        # [item, store, day] demand for the HISTORY_DAYS before AS_OF
    future: np.ndarray         # [item, store, day] demand for the HORIZON_DAYS from AS_OF (scoring only)
    batches: pd.DataFrame      # batch_id, item_idx, store_idx, batch_no, expiry_day, qty, unit_cost
    as_of: dt.date = AS_OF

    @property
    def history_dates(self) -> pd.DatetimeIndex:
        return pd.date_range(end=pd.Timestamp(self.as_of) - pd.Timedelta(days=1), periods=self.history.shape[2])

    @property
    def future_dates(self) -> pd.DatetimeIndex:
        return pd.date_range(start=pd.Timestamp(self.as_of), periods=self.future.shape[2])


def generate(seed: int = 42, n_items: int = 300) -> Scenario:
    rng = np.random.default_rng(seed)
    n_stores = len(STORES)
    total_days = HISTORY_DAYS + HORIZON_DAYS
    start = AS_OF - dt.timedelta(days=HISTORY_DAYS)
    days = np.arange(total_days)
    dow = np.array([(start + dt.timedelta(days=int(d))).weekday() for d in days])
    doy = np.array([(start + dt.timedelta(days=int(d))).timetuple().tm_yday for d in days])

    # ---- items
    names, used = [], set()
    while len(names) < n_items:
        brand = rng.choice(SYL[0]) + rng.choice(SYL[1]) + rng.choice(SYL[2])
        form = rng.choice(list(FORMS))
        name = f"{brand} {rng.choice(FORMS[form])} {form}"
        if name not in used:
            used.add(name)
            names.append(name)
    base = np.exp(rng.uniform(np.log(0.15), np.log(25), n_items))            # units/day across all stores
    shares = rng.dirichlet(STORE_WEIGHTS * 6, size=n_items)                    # [item, store]
    seasonal = rng.random(n_items) < 0.25
    amp = np.where(seasonal, rng.uniform(0.35, 0.8, n_items), 0.0)
    peak = rng.integers(1, 366, n_items)
    trend = rng.normal(0, 0.2, n_items)                                         # growth per year
    unit_cost = np.round(np.clip(np.exp(rng.normal(np.log(45), 1.1, n_items)), 2, 2500), 2)

    season = 1 + amp[:, None] * np.cos(2 * np.pi * (doy[None, :] - peak[:, None]) / 365.25)
    growth = np.exp(trend[:, None] * (days[None, :] - HISTORY_DAYS) / 365.25)
    mean = (base[:, None, None] * shares[:, :, None] * WEEKLY[dow][None, None, :]
            * season[:, None, :] * growth[:, None, :])
    k = 3.0  # over-dispersion: demand is lumpier than Poisson
    demand = rng.poisson(rng.gamma(k, mean / k)).astype(np.int32)
    history, future = demand[:, :, :HISTORY_DAYS], demand[:, :, HISTORY_DAYS:]

    items = pd.DataFrame({"item_id": np.arange(100001, 100001 + n_items), "item_name": names,
                          "unit_cost": unit_cost, "seasonal": seasonal})

    # ---- stock on hand: days of cover vary a lot between stores, which is where waste comes from
    recent = history[:, :, -60:].mean(axis=2)
    rows, batch_id = [], 700001
    letters = list("ABCDEFGHJKLMNPRSTUVWXYZ")
    for i in range(n_items):
        for s in range(n_stores):
            if rng.random() < 0.12:
                continue
            cover = float(np.exp(rng.normal(np.log(70), 0.75)))
            units = int(round(cover * max(recent[i, s], 0.05)))
            if s == 0:  # the main store often holds bulk stock it rarely sells itself
                units += int(rng.integers(0, 3)) * int(max(1, recent[i].sum() * 20))
            if units < 1:
                continue
            n_batches = int(rng.choice([1, 1, 2, 3]))
            parts = rng.multinomial(units, rng.dirichlet(np.ones(n_batches)))
            for q in parts:
                if q < 1:
                    continue
                rows.append({
                    "batch_id": batch_id, "item_idx": i, "store_idx": s,
                    "batch_no": "".join(rng.choice(letters, 2)) + f"{rng.integers(0, 1000):03d}"
                                + "".join(rng.choice(letters, 3)),
                    "expiry_day": int(rng.integers(20, 420)), "qty": int(q), "unit_cost": float(unit_cost[i]),
                })
                batch_id += 1
    batches = pd.DataFrame(rows)
    return Scenario(items=items, stores=list(STORES), history=history, future=future, batches=batches)
