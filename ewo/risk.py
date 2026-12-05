"""Expiry risk: how much of each batch is likely to expire before it is sold.

Stock in a store is sold first-expiry-first-out (FEFO). With every batch on the shelf from day 0,
FEFO has a closed form: sorted by expiry, batch k sells
    sold_k = min(qty_k, D(expiry_k) - sum of sold_j for earlier batches j)
where D(t) is cumulative demand up to day t. Demand is simulated many times around the forecast
(gamma-Poisson, with over-dispersion estimated from each item's history), giving expected waste
and the probability of any waste per batch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def dispersion(history: np.ndarray, days: int = 90) -> np.ndarray:
    """Gamma-Poisson shape k per item and store (large k = close to Poisson)."""
    h = history[:, :, -days:].astype(float)
    m, v = h.mean(axis=2), h.var(axis=2)
    excess = v - m
    k = np.divide(m * m, excess, out=np.full_like(m, 50.0), where=excess > 1e-9)
    return np.clip(k, 0.5, 50.0)


def fefo_sold(qty: np.ndarray, cum_at_expiry: np.ndarray) -> np.ndarray:
    """qty [n_batches] sorted by expiry; cum_at_expiry [sims, n_batches] -> sold [sims, n_batches]."""
    sold = np.zeros_like(cum_at_expiry, dtype=float)
    used = np.zeros(cum_at_expiry.shape[0])
    for k in range(len(qty)):
        sold[:, k] = np.clip(np.minimum(qty[k], cum_at_expiry[:, k] - used), 0, None)
        used += sold[:, k]
    return sold


def expiry_risk(batches: pd.DataFrame, forecast: np.ndarray, k: np.ndarray | None, horizon: int,
                sims: int = 300, seed: int = 0) -> pd.DataFrame:
    """Expected units expiring unsold per batch. k=None means the forecast is exact (no simulation)."""
    rng = np.random.default_rng(seed)
    out = batches.copy()
    out["exp_waste"] = 0.0
    out["p_waste"] = 0.0
    for (i, s), g in batches.groupby(["item_idx", "store_idx"]):
        g = g.sort_values("expiry_day")
        mean = forecast[i, s, :horizon]
        if k is None:
            demand = mean[None, :]
        else:
            shape = k[i, s]
            demand = rng.poisson(rng.gamma(shape, np.maximum(mean, 1e-9)[None, :] / shape, size=(sims, horizon)))
        cum = np.cumsum(demand, axis=1)
        exp_day = g["expiry_day"].to_numpy()
        col = np.clip(exp_day - 1, 0, horizon - 1)
        cum_at = np.where(exp_day[None, :] >= 1, cum[:, col], 0)
        sold = fefo_sold(g["qty"].to_numpy(float), cum_at)
        waste = np.where(exp_day[None, :] <= horizon, g["qty"].to_numpy(float)[None, :] - sold, 0.0)
        out.loc[g.index, "exp_waste"] = waste.mean(axis=0)
        out.loc[g.index, "p_waste"] = (waste > 0.5).mean(axis=0)
    out["exp_waste_value"] = out["exp_waste"] * out["unit_cost"]
    return out
