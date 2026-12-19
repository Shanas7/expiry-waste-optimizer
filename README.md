# Expiry Waste Optimizer

Hospital pharmacies throw away medicines that expire on one store's shelf while another store
in the same hospital would have sold them. This project forecasts demand per item and store,
estimates how much of every batch will expire unsold, and plans **inter-store transfers** that
save the most money. Each plan is then scored against the demand that *actually* happened.

**Pipeline:** forecast → expiry risk (Monte Carlo + FEFO) → transfer plan (linear programming) → day-by-day simulation → dashboard and REST API.

![Opening scene: medicine boxes move along five store lanes toward their expiry date. Boxes the plan moves to a store that sells them in time turn green, the rest turn red at expiry, a waste-cut counter climbs to 62%, and the headline appears](docs/opening-scene.gif)

The report (`output/report.html`, one self-contained file) opens with a short scene of the plan at work, then the finding and a worked example:

![Report overview: "Moving medicines between stores cuts expiry waste by 62%", key figures, and six months of cumulative waste with no action versus the plan](docs/overview.png)

"How it works" has one chart per step, all drawn from the run: a forecast against actual demand, the batches most likely to expire, a map of the planned transfers between stores, and the held-out check.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.png">
  <img alt="How it works: forecast vs actual, batches at risk, transfer network between the five stores, and held-out results" src="docs/how-it-works.png">
</picture>

## Results

The planner was designed and tuned on **one development scenario (seed 42) only**. It was then run on **5 held-out scenarios** (seeds 7, 31, 99, 123, 2024). Each scenario has 300 items, 5 stores, about 2,000 batches and about ₹1.4 crore of stock, over a 180-day horizon.

**Waste cut versus doing nothing**, mean ± SD over the 5 held-out scenarios:

| Policy | Waste reduction | Net savings per 6 months (mean) |
|---|---|---|
| Transfer plan from a 28-day average forecast | 60.6% ± 5.8 | ₹11.5 lakh |
| **Transfer plan from the weekday + seasonal forecast** | **62.3% ± 5.9** | **₹11.8 lakh** |
| Perfect knowledge of future demand (ceiling) | 71.4% ± 4.1 | ₹13.5 lakh |

**Forecast accuracy** (30-day WAPE over the 180-day horizon, development scenario):

| | Naive 28-day average | Weekday + seasonal model |
|---|---|---|
| All items | 29.2% | **21.5%** |
| Seasonal items | 53.6% | **23.0%** |

**What the numbers say:**
- **Moving stock is most of the win.** Even a simple forecast removes about 60% of expiry waste.
- **A better forecast adds about 2 points of waste cut on average**, and it matters most for seasonal items.
- **The perfect-knowledge plan shows the ceiling** (about 71%). Stores can only absorb what they will actually sell before expiry, so not all waste can be avoided.
- **Nothing is scored against the planner's own forecast.** Every plan is simulated against the demand that really happened, sold first-expiry-first-out (FEFO).

## How it works

| Step | Module | Method |
|---|---|---|
| Forecast | `ewo/forecast.py` | Recent 28-day level × each item's weekday profile (shrunk toward flat for slow movers) × last year's seasonal curve, applied only when the item is clearly seasonal. Scored by WAPE on 30-day totals. |
| Expiry risk | `ewo/risk.py` | 300 demand simulations per item and store (gamma-Poisson, with over-dispersion estimated from history). A closed-form FEFO rule gives each batch's expected unsold units and chance of waste. A test checks it against the day-by-day simulator. |
| Transfer plan | `ewo/optimize.py` | One linear program per item (SciPy HiGHS). It maximises value saved minus handling cost. Constraints: a batch ships at most its expected unsold units; a destination absorbs only what it is forecast to sell before each expiry date, after its own stock; at-risk stores don't receive. Moves under ₹150 are dropped. |
| Scoring | `ewo/simulate.py` | Day-by-day FEFO simulation on the actual future demand, with a 2-day transfer lead time and ₹1.5/unit handling cost. |
| Interfaces | `ewo/report.py`, `ewo/api.py` | Interactive report (single HTML file, no dependencies): a short opening scene, then five views: the headline result with a six-month waste timeline, one chart per step with an animated transfer map, results by policy and store, and searchable transfer-plan and at-risk tables with CSV export. Light and dark mode; works on phones. Plus a FastAPI service. |

**The one tuned setting:** the share of a destination's forecast the plan may rely on. It was swept from 0.6 to 1.5 on the development scenario. Savings peaked at 1.0–1.1, and **1.0** was chosen: never plan to sell more than the forecast.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m ewo bench             # all policies on the 5 held-out scenarios (about 1 minute)
python -m ewo demo              # development scenario -> output/report.html, transfer_plan.csv, at_risk_batches.csv
uvicorn ewo.api:app --reload    # REST API, docs at http://127.0.0.1:8000/docs
pytest                          # 7 tests
```

### The report

Open `output/report.html` in any modern browser. Everything is inline in that one file: no server, no internet connection and no build step. To serve it instead, run `python -m http.server 8000 --directory output` and open http://localhost:8000/report.html.

- **Five views:** Overview, How it works, Results, Transfer plan and At-risk batches. The two tables have search (press `/`), filters, sorting, paging and CSV export of the filtered rows. Selecting a medicine in the at-risk chart, or a store on the transfer map, opens the matching table already filtered.
- **Opening scene:** about 4 seconds, once per visit (per browser tab). Skip it with the button or `Esc`. With reduced motion turned on in the operating system, a short fade replaces it. Replay it with the replay button (↻) in the top bar, or add `?intro=1` to the address (`?intro=0` skips it).
- **Light and dark mode** follow the system setting; the moon/sun button switches and remembers the choice. Charts have hover tooltips and a table view, and the layout reflows on phones.

<p>
  <img alt="Transfer plan view: search, from-store and to-store filters, CSV export, and a sortable table of transfers by value saved" src="docs/transfer-plan.png" width="68%">&nbsp;
  <img alt="The overview on a phone, in dark mode" src="docs/mobile.png" width="27%">
</p>

**API:**

| Endpoint | Returns |
|---|---|
| `GET /health` | Service status |
| `GET /scenarios/{seed}` | Items, stores, batches and stock value |
| `GET /scenarios/{seed}/plan?safety=1.0&lead_days=2&limit=50` | Savings summary and the top transfers |
| `GET /scenarios/{seed}/at-risk?limit=50` | Batches most likely to expire unsold |

## Data and limitations

No real hospital data is used. `ewo/generate.py` builds a synthetic network:
- 300 items across 5 stores (main store, OP, IP, emergency and ward pharmacies);
- lumpy daily demand with weekday patterns, yearly seasonality for about 25% of items, and slow trends;
- stock whose days of cover vary widely between stores, which is what creates waste.

It produces 420 days of history for the forecaster, and 180 days of "actual" future demand that is used only for scoring.

**Limitations:**
- The model assumes no new purchases during the horizon, so it measures how well existing stock is used, not reordering.
- Results come from synthetic demand. On real data, the forecast and the safety setting would need re-checking on a held-out period.
- Transfer cost is linear (₹1.5/unit, plus a ₹150 minimum move). A fixed cost per delivery run would need a mixed-integer model.

## Project structure

```
ewo/
  generate.py   synthetic demand + stock (history / future split)
  forecast.py   naive and weekday + seasonal forecasts, WAPE
  risk.py       Monte Carlo expiry risk with closed-form FEFO
  optimize.py   per-item linear program for transfers
  simulate.py   day-by-day FEFO scoring on actual demand
  pipeline.py   policies: no action, naive, seasonal, perfect foresight
  report.py     report data for dashboard_template.html (the report page) + CSV/JSON outputs
  api.py        FastAPI service
  __main__.py   CLI: demo, bench
tests/          FEFO maths, simulation, forecasting, planning constraints, API
```

**Tech:** Python, NumPy, Pandas, SciPy (linear programming), FastAPI, pytest, HTML/CSS/JS
