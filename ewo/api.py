"""REST API for the planner.

    uvicorn ewo.api:app --reload      # then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, Query

from .generate import Scenario, generate
from .optimize import PlanConfig
from .pipeline import run_policy, savings

app = FastAPI(title="Expiry Waste Optimizer", version="0.1.0",
              description="Forecast demand, score expiry risk and plan inter-store transfers for a pharmacy network.")


@lru_cache(maxsize=8)
def _scenario(seed: int) -> Scenario:
    return generate(seed)


@lru_cache(maxsize=32)
def _run(seed: int, safety: float, lead_days: int, sims: int):
    sc = _scenario(seed)
    base = run_policy(sc, "no_action").outcome
    res = run_policy(sc, "seasonal_plan", PlanConfig(safety=safety, lead_days=lead_days), sims=sims)
    return sc, base, res


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/scenarios/{seed}")
def scenario_summary(seed: int) -> dict:
    sc = _scenario(seed)
    return {"seed": seed, "as_of": sc.as_of.isoformat(), "items": len(sc.items), "stores": sc.stores,
            "batches": len(sc.batches), "stock_value": round(float((sc.batches.qty * sc.batches.unit_cost).sum()), 2)}


@app.get("/scenarios/{seed}/plan")
def transfer_plan(seed: int,
                  safety: float = Query(1.0, ge=0.1, le=2.0, description="Share of destination forecast to rely on"),
                  lead_days: int = Query(2, ge=0, le=14), sims: int = Query(300, ge=20, le=2000),
                  limit: int = Query(50, ge=1, le=1000)) -> dict:
    sc, base, res = _run(seed, safety, lead_days, sims)
    names = sc.items["item_name"].to_numpy()
    plan = res.plan.sort_values("value", ascending=False).head(limit)
    return {
        "summary": {"waste_no_action": round(base["waste_value"], 2), "waste_with_plan": round(res.outcome["waste_value"], 2),
                    "moves": res.outcome["moves"], "units_moved": res.outcome["transfer_units"],
                    **savings(base, res.outcome)},
        "moves": [{"item": str(names[int(m.item_idx)]), "batch_no": m.batch_no, "from": sc.stores[int(m.from_store)],
                   "to": sc.stores[int(m.to_store)], "units": int(m.units), "expiry_day": int(m.expiry_day),
                   "value": round(float(m.value), 2)} for m in plan.itertuples()],
    }


@app.get("/scenarios/{seed}/at-risk")
def at_risk(seed: int, sims: int = Query(300, ge=20, le=2000), limit: int = Query(50, ge=1, le=1000)) -> list[dict]:
    sc, _, res = _run(seed, 1.0, 2, sims)
    names = sc.items["item_name"].to_numpy()
    top = res.risk[res.risk.exp_waste >= 1].sort_values("exp_waste_value", ascending=False).head(limit)
    return [{"item": str(names[int(r.item_idx)]), "store": sc.stores[int(r.store_idx)], "batch_no": r.batch_no,
             "expiry_day": int(r.expiry_day), "qty": int(r.qty), "expected_unsold": round(float(r.exp_waste), 1),
             "chance_of_waste": round(float(r.p_waste), 3), "value_at_risk": round(float(r.exp_waste_value), 2)}
            for r in top.itertuples()]
