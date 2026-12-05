"""Command line.

    python -m ewo demo  --out output     # one scenario: forecasts, risk, transfer plan, dashboard
    python -m ewo bench --out output     # all policies on held-out scenarios (run before demo for the chart)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from . import forecast as fc
from .generate import HORIZON_DAYS, generate
from .pipeline import POLICIES, run_policy, savings
from .report import write_outputs

DEV_SEED = 42                      # the only scenario used while designing and tuning
TEST_SEEDS = [7, 123, 2024, 31, 99]


def demo(seed: int, out: Path) -> None:
    t0 = time.perf_counter()
    sc = generate(seed)
    results = {p: run_policy(sc, p) for p in POLICIES}
    base = results["no_action"].outcome
    acc = {
        "naive": fc.accuracy(results["naive_plan"].forecast, sc.future),
        "seasonal": fc.accuracy(results["seasonal_plan"].forecast, sc.future),
    }
    m = sc.items["seasonal"].to_numpy()
    acc["naive_seasonal_items"] = fc.accuracy(results["naive_plan"].forecast[m], sc.future[m])
    acc["seasonal_seasonal_items"] = fc.accuracy(results["seasonal_plan"].forecast[m], sc.future[m])
    elapsed = time.perf_counter() - t0
    write_outputs(sc, results, acc, out, elapsed)

    print(f"Scenario seed {seed}: {len(sc.items)} items, {len(sc.stores)} stores, {len(sc.batches)} batches, "
          f"{HORIZON_DAYS}-day horizon ({elapsed:.1f}s)")
    print(f"Forecast 30-day WAPE: naive {acc['naive']['wape_30d']:.1%} -> seasonal {acc['seasonal']['wape_30d']:.1%}")
    print(f"No action: waste Rs {base['waste_value']:,.0f}")
    for p in ("naive_plan", "seasonal_plan", "oracle_plan"):
        s = savings(base, results[p].outcome)
        print(f"{p:14s} {results[p].outcome['moves']:4d} moves  waste -{s['waste_reduction']:.1%}  "
              f"net savings Rs {s['net_savings']:,.0f}")
    print(f"Outputs -> {out.resolve()}")


def bench(seeds: list[int], out: Path) -> None:
    rows = []
    for seed in seeds:
        sc = generate(seed)
        base = run_policy(sc, "no_action").outcome
        for p in POLICIES:
            o = base if p == "no_action" else run_policy(sc, p).outcome
            s = savings(base, o)
            rows.append({"seed": seed, "policy": p, "waste_value": o["waste_value"], "moves": o["moves"],
                         "transfer_units": o["transfer_units"], **s})
        print(f"seed {seed} done")
    res = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "benchmark.csv", index=False)
    summary = res.groupby("policy")[["waste_reduction", "net_savings"]].agg(["mean", "std"]).round(4)
    summary = summary.reindex(list(POLICIES))
    print(f"\nHeld-out scenarios {seeds}:\n{summary.to_string()}")


def main() -> None:
    p = argparse.ArgumentParser(prog="ewo", description="Hospital pharmacy expiry waste optimizer")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo"); d.add_argument("--seed", type=int, default=DEV_SEED); d.add_argument("--out", type=Path, default=Path("output"))
    b = sub.add_parser("bench"); b.add_argument("--seeds", type=int, nargs="+", default=TEST_SEEDS); b.add_argument("--out", type=Path, default=Path("output"))
    args = p.parse_args()
    demo(args.seed, args.out) if args.cmd == "demo" else bench(args.seeds, args.out)


if __name__ == "__main__":
    main()
