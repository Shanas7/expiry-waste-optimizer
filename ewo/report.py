"""Outputs: transfer plan and at-risk batches as CSV, a JSON summary, and the interactive dashboard."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .generate import HORIZON_DAYS, Scenario
from .pipeline import POLICIES, savings

TEMPLATE = Path(__file__).with_name("dashboard_template.html")


def _date(sc: Scenario, day: int) -> str:
    return (pd.Timestamp(sc.as_of) + pd.Timedelta(days=int(day))).strftime("%d %b %Y")


def _benchmark(out_dir: Path) -> dict | None:
    path = out_dir / "benchmark.csv"
    if not path.exists():
        return None
    res = pd.read_csv(path)
    agg = res.groupby("policy")[["waste_reduction", "net_savings"]].agg(["mean", "std"])
    rows = [{"policy": p, "label": POLICIES[p], "reduction": float(agg.at[p, ("waste_reduction", "mean")]),
             "reduction_sd": float(agg.at[p, ("waste_reduction", "std")]),
             "net": float(agg.at[p, ("net_savings", "mean")])} for p in POLICIES if p in agg.index]
    return {"seeds": sorted(int(s) for s in res["seed"].unique()), "policies": rows}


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
    stock_value = float((sc.batches["qty"] * sc.batches["unit_cost"]).sum())
    data = {
        "meta": {"as_of": sc.as_of.strftime("%d %b %Y"), "items": int(len(sc.items)), "stores": sc.stores,
                 "batches": int(len(sc.batches)), "stock_value": stock_value, "horizon": HORIZON_DAYS,
                 "seconds": round(elapsed, 1)},
        "accuracy": acc,
        "policies": policies,
        "by_store": {"before": base["by_store"]["waste_value"],
                     "after": chosen.outcome["by_store"]["waste_value"]},
        "plan": [{"i": r["item"], "b": r["batch_no"], "f": r["from"], "t": r["to"], "u": int(r["units"]),
                  "e": r["expiry"], "d": int(r["expiry_day"]), "c": float(r["unit_cost"]), "v": float(r["value"])}
                 for _, r in plan.iterrows()],
        "risk": [{"i": r["item"], "s": r["store"], "b": r["batch_no"], "e": r["expiry"], "d": int(r["expiry_day"]),
                  "q": int(r["qty"]), "w": round(float(r["exp_waste"]), 1), "p": round(float(r["p_waste"]), 3),
                  "v": round(float(r["exp_waste_value"]), 2), "m": int(r["moved"])}
                 for _, r in at_risk.head(300).iterrows()],
        "bench": _benchmark(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps({k: v for k, v in data.items() if k not in ("plan", "risk")},
                                                     indent=2), encoding="utf-8")
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    (out_dir / "report.html").write_text(TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", blob),
                                         encoding="utf-8")
    return data
