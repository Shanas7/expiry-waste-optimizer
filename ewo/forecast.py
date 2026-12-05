"""Daily demand forecasts per item and store, and how to score them.

* naive    - the mean of the last 28 days, repeated (what a spreadsheet reorder sheet does).
* seasonal - the same recent level, shaped by the item's weekday pattern and by last year's
             seasonal curve when the item is clearly seasonal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RECENT_DAYS = 28
WEEKDAY_WEEKS = 16
SEASONAL_STRENGTH_MIN = 0.15  # below this, an item's yearly curve is treated as noise
SEASON_RATIO_CLIP = (0.25, 4.0)


def naive_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    level = history[:, :, -RECENT_DAYS:].mean(axis=2)
    return np.repeat(level[:, :, None], horizon, axis=2).astype(float)


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average along the last axis, same length (edges use what is available)."""
    kernel = np.ones(window)
    num = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), -1, x)
    den = np.convolve(np.ones(x.shape[-1]), kernel, mode="same")
    return num / den


def seasonal_forecast(history: np.ndarray, history_dates: pd.DatetimeIndex, horizon: int) -> np.ndarray:
    n_items, n_stores, n_days = history.shape
    future_dates = pd.date_range(history_dates[-1] + pd.Timedelta(days=1), periods=horizon)

    # 1. weekday profile per item (pooled over stores, shrunk toward flat for slow movers)
    recent = history[:, :, -WEEKDAY_WEEKS * 7:].sum(axis=1)                 # [item, day]
    dows = history_dates[-WEEKDAY_WEEKS * 7:].day_of_week.to_numpy()
    by_dow = np.stack([recent[:, dows == d].mean(axis=1) for d in range(7)], axis=1)
    overall = by_dow.mean(axis=1, keepdims=True)
    raw = np.divide(by_dow, overall, out=np.ones_like(by_dow), where=overall > 0)
    n_units = recent.sum(axis=1, keepdims=True)
    weight = n_units / (n_units + 200.0)
    weekday = 1 + weight * (raw - 1)                                           # [item, 7]

    # 2. yearly seasonal ratio per item: last year's level at the future date vs. last year's
    #    level at the matching "recent" window
    pooled = history.sum(axis=1).astype(float)                                 # [item, day]
    smooth = _moving_average(pooled, 29)
    year_mean = smooth[:, -365:].mean(axis=1, keepdims=True)
    strength = np.divide(smooth[:, -365:].std(axis=1, keepdims=True), year_mean,
                         out=np.zeros_like(year_mean), where=year_mean > 0)
    ago_recent = smooth[:, n_days - 365 - RECENT_DAYS:n_days - 365].mean(axis=1, keepdims=True)
    idx = np.clip(n_days - 365 + np.arange(horizon), 0, n_days - 1)
    ago_future = smooth[:, idx]
    ratio = np.divide(ago_future, ago_recent, out=np.ones_like(ago_future), where=ago_recent > 0)
    ratio = np.clip(ratio, *SEASON_RATIO_CLIP)
    ratio = np.where(strength > SEASONAL_STRENGTH_MIN, ratio, 1.0)             # [item, horizon]

    # 3. recent level per item and store, with the weekday effect taken out
    rec_dows = history_dates[-RECENT_DAYS:].day_of_week.to_numpy()
    rec_weekday = weekday[:, rec_dows].mean(axis=1)                            # [item]
    level = history[:, :, -RECENT_DAYS:].mean(axis=2) / rec_weekday[:, None]   # [item, store]

    fdow = future_dates.day_of_week.to_numpy()
    return level[:, :, None] * weekday[:, None, fdow] * ratio[:, None, :]


def accuracy(forecast: np.ndarray, actual: np.ndarray, bucket: int = 30) -> dict:
    """WAPE (weighted absolute % error) daily and on `bucket`-day totals, plus bias."""
    a = actual.astype(float)
    daily = np.abs(forecast - a).sum() / max(a.sum(), 1)
    n = (a.shape[2] // bucket) * bucket
    fb = forecast[:, :, :n].reshape(*a.shape[:2], -1, bucket).sum(axis=3)
    ab = a[:, :, :n].reshape(*a.shape[:2], -1, bucket).sum(axis=3)
    bucketed = np.abs(fb - ab).sum() / max(ab.sum(), 1)
    bias = (forecast.sum() - a.sum()) / max(a.sum(), 1)
    return {"wape_daily": round(float(daily), 4), f"wape_{bucket}d": round(float(bucketed), 4),
            "bias": round(float(bias), 4)}
