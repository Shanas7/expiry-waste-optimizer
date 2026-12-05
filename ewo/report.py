"""Outputs: transfer plan and at-risk batches as CSV, a JSON summary, and the interactive dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .generate import HORIZON_DAYS, Scenario
from .pipeline import POLICIES, savings

TEMPLATE = Path(__file__).with_name("dashboard_template.html")


def _date(sc: Scenario, day: int) -> str:
    return (pd.Timestamp(sc.as_of) + pd.Timedelta(days=int(day))).strftime("%d %b %Y")


def _benchmark(out_dir: Path) -> dict | None:
    """Baseline vs plans on held-out scenarios, from `python -m ewo bench` run into the same folder."""
    path = out_dir / "benchmark.csv"
    if not path.exists():
        return None
    res = pd.read_csv(path)
    agg = res.groupby("policy")[["waste_reduction", "net_savings"]].agg(["mean", "std"])
    rows = []
    for p in POLICIES:
        if p not in agg.index:
            continue
        per_seed = res[res["policy"] == p].sort_values("seed")
        rows.append({"policy": p, "label": POLICIES[p],
                     "reduction": float(agg.at[p, ("waste_reduction", "mean")]),
                     "reduction_sd": float(agg.at[p, ("waste_reduction", "std")]),
                     "net": float(agg.at[p, ("net_savings", "mean")]),
                     "seeds": [round(float(x), 4) for x in per_seed["waste_reduction"]]})
    return {"seeds": sorted(int(s) for s in res["seed"].unique()), "policies": rows}


def _forecast_example(sc: Scenario, naive: np.ndarray, seasonal: np.ndarray) -> dict:
    """Weekly demand for one busy seasonal item (all stores): history, actual future and both forecasts."""
    weeks_f, weeks_h = HORIZON_DAYS // 7, 26
    def weekly(a: np.ndarray, n: int) -> np.ndarray:
        return a[:, :n * 7].reshape(a.shape[0], n, 7).sum(axis=2)
    actual = weekly(sc.future.sum(axis=1).astype(float), weeks_f)
    nv, ss = weekly(naive.sum(axis=1), weeks_f), weekly(seasonal.sum(axis=1), weeks_f)
    total = np.maximum(actual.sum(axis=1), 1)
    err_n, err_s = np.abs(nv - actual).sum(axis=1) / total, np.abs(ss - actual).sum(axis=1) / total
    seasonal_items = sc.items["seasonal"].to_numpy()
    score = np.where(seasonal_items & (err_s < err_n - 0.10), total, -1)
    if score.max() <= 0:
        score = np.where(seasonal_items, total, -1)
    i = int(np.argmax(score))
    hist = sc.history.sum(axis=1)[i, -weeks_h * 7:].reshape(weeks_h, 7).sum(axis=1)
    return {"item": str(sc.items["item_name"].iat[i]), "weeks_history": weeks_h,
            "history": hist.astype(int).tolist(), "actual": actual[i].round(1).tolist(),
            "naive": nv[i].round(1).tolist(), "seasonal": ss[i].round(1).tolist(),
            "wape_naive": round(float(err_n[i]), 4), "wape_seasonal": round(float(err_s[i]), 4)}


def write_outputs(sc: Scenario, results: dict, acc: dict, out_dir: Path, elapsed: float) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = sc.items["item_name"].to_numpy()
    base = results["no_action"].outcome
    chosen = results["seasonal_plan"]

    plan = chosen.plan.copy()
    plan["item"] = names[plan["item_idx"].astype(int)]
    plan["from"] = [sc.stores[int(s)] for s in plan["from_store"]]
    plan["to"] = [sc.stores[int(s)] for s in plan["to_store"]]
    plan["expiry"] = [_date(sc, d) for d in plan["expiry_day"]]
    plan = plan.sort_values("value", ascending=False)
    plan[["item", "batch_no", "from", "to", "units", "expiry", "unit_cost", "value"]].to_csv(
        out_dir / "transfer_plan.csv", index=False)

    risk = chosen.risk.copy()
    moved = plan.groupby("batch_id")["units"].sum()
    risk["moved"] = risk["batch_id"].map(moved).fillna(0).astype(int)
    risk["item"] = names[risk["item_idx"].astype(int)]
    risk["store"] = [sc.stores[int(s)] for s in risk["store_idx"]]
    risk["expiry"] = [_date(sc, d) for d in risk["expiry_day"]]
    at_risk = risk[risk["exp_waste"] >= 1].sort_values("exp_waste_value", ascending=False)
    at_risk[["item", "store", "batch_no", "expiry", "qty", "exp_waste", "p_waste", "exp_waste_value", "moved"]].round(
        3).to_csv(out_dir / "at_risk_batches.csv", index=False)

    policies = []
    for p, label in POLICIES.items():
        o = results[p].outcome
        policies.append({"policy": p, "label": label, "waste_value": o["waste_value"], "moves": o["moves"],
                         "transfer_units": o["transfer_units"], **savings(base, o)})
    stock_by_store = (sc.batches["qty"] * sc.batches["unit_cost"]).groupby(sc.batches["store_idx"]).sum()
    flows = (plan.groupby(["from_store", "to_store"])
             .agg(units=("units", "sum"), value=("value", "sum"), moves=("units", "size")).reset_index())
    data = {
        "meta": {"as_of": sc.as_of.strftime("%d %b %Y"), "as_of_iso": sc.as_of.isoformat(),
                 "items": int(len(sc.items)), "stores": sc.stores, "batches": int(len(sc.batches)),
                 "stock_value": float(stock_by_store.sum()), "horizon": HORIZON_DAYS, "seconds": round(elapsed, 1)},
        "accuracy": acc,
        "policies": policies,
        "curves": {p: np.cumsum(results[p].outcome["waste_by_day"]).round(0).tolist() for p in POLICIES},
        "by_store": {"before": base["by_store"]["waste_value"], "after": chosen.outcome["by_store"]["waste_value"],
                     "stock": [round(float(stock_by_store.get(s, 0.0)), 2) for s in range(len(sc.stores))]},
        "flows": [{"f": int(r.from_store), "t": int(r.to_store), "u": int(r.units), "v": round(float(r.value), 2),
                   "n": int(r.moves)} for r in flows.itertuples()],
        "risk_total": {"batches": int(len(at_risk)), "value": round(float(at_risk["exp_waste_value"].sum()), 2)},
        "forecast_example": _forecast_example(sc, results["naive_plan"].forecast, chosen.forecast),
        "plan": [{"i": r["item"], "b": r["batch_no"], "f": r["from"], "t": r["to"], "u": int(r["units"]),
                  "e": r["expiry"], "d": int(r["expiry_day"]), "c": float(r["unit_cost"]), "v": float(r["value"])}
                 for _, r in plan.iterrows()],
        "risk": [{"i": r["item"], "s": r["store"], "b": r["batch_no"], "e": r["expiry"], "d": int(r["expiry_day"]),
                  "q": int(r["qty"]), "w": round(float(r["exp_waste"]), 1), "p": round(float(r["p_waste"]), 3),
                  "v": round(float(r["exp_waste_value"]), 2), "m": int(r["moved"])}
                 for _, r in at_risk.head(300).iterrows()],
        "bench": _benchmark(out_dir),
    }
    summary = {k: v for k, v in data.items() if k not in ("plan", "risk", "curves", "forecast_example")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    (out_dir / "report.html").write_text(TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", blob),
                                         encoding="utf-8")
    return data
