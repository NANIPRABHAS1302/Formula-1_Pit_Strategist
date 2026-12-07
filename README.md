# Formula-1 Pit Strategist

Production-ready, full-stack Formula 1 pit strategy, tyre degradation, calibrated Safety Car prediction, Reinforcement Learning (`MaskablePPO`), and Constructors' Championship Monte Carlo simulation platform.

Built with a decoupled **Next.js 15 (App Router, TypeScript, Tailwind CSS, Recharts)** pit-wall frontend and a **FastAPI (Python 3.12, Pydantic v2)** ML/RL backend — zero Streamlit, zero paid/authenticated data feeds.

---

## Architecture Overview

```text
Formula-1_Pit_Strategist/
├── backend/
│   ├── app/                  # FastAPI server, Pydantic v2 schemas, lifespan model loader, REST routes
│   ├── src/
│   │   ├── data/             # Zero-auth OpenF1 + Jolpica-F1 clients & physics-consistent fallback generator
│   │   ├── features/         # Leakage-free feature engineering & weekend/season GroupKFold splits
│   │   ├── models/           # LightGBM + XGBoost lap-time/deg regressors, SHAP, Platt-calibrated SC classifier
│   │   ├── simulation/       # F1 physics engine, Gymnasium F1RaceEnv (with action_masks), DP/fixed baselines, Constructors MC
│   │   └── rl/               # MaskablePPO (sb3-contrib) trainer, 100-seed benchmark, fast API inference
│   └── tests/                # Pytest coverage for features, models, simulation, and every FastAPI endpoint
├── frontend/
│   └── src/
│       ├── app/              # Pit Wall (/), Strategy Lab (/strategy), Telemetry (/telemetry), Planner (/planner), Constructors (/constructors)
│       ├── components/       # Navbar, TyreBadge, KpiCard, StintTimeline, DegradationChart, ShapChart
│       └── lib/              # Typed FastAPI fetch client & shared TypeScript interfaces
├── config/config.yaml        # Centralized data, feature, ML, RL, and API configuration
├── data/sample/              # Compact reproducible fixture for offline CI & tests
├── reports/metrics.json      # Measured benchmark results written by train_all.py & train_ppo.py
├── docker-compose.yml        # Multi-service backend + frontend container orchestration
└── .github/workflows/ci.yml  # Automated backend pytest + frontend TypeScript/Next.js build CI
```

---

## Measured Pipeline Benchmarks (`reports/metrics.json`)

All metrics below are directly measured from `python -m src.models.train_all` and `python -m src.rl.train_ppo` under a **strict zero-leakage split** (trained on seasons `< 2025`, evaluated on held-out `2025` race weekends + 5-fold `GroupKFold` grouped by `race_weekend_id`).

### 1. Lap-Time & Tyre Degradation Regression (Clean Laps)
- **Dataset:** 24,516 total laps across 36 race weekends (2023–2025, 12 circuits), 21,306 clean laps after filtering Lap 1, in-laps, out-laps, SC/VSC laps, and `>1.07x` median outliers.
- **Holdout Split:** 14,310 train laps (24 weekends) / 6,996 test laps (12 weekends).

| Model | Holdout MAE (s) | Holdout RMSE (s) | Holdout R² | 5-Fold GroupKFold MAE (s) |
| :--- | :---: | :---: | :---: | :---: |
| **LightGBM** | `0.2615` | `0.3320` | `0.9428` | `0.3438` |
| **XGBoost** | `0.2657` | `0.3366` | `0.9412` | `0.3446` |
| **50/50 Ensemble** | **`0.2614`** | **`0.3313`** | **`0.9430`** | — |

**Top SHAP Drivers (`TreeExplainer`, mean `|SHAP|` in sec/lap):**
1. `constructor_pace_offset` (`0.4489s`)
2. `compound_id` (`0.2703s`)
3. `tyre_age_delta` (`0.2305s`)
4. `stint_number` (`0.1921s`)
5. `tyre_age` (`0.1046s`)
6. `lap_number` (`0.0767s`)
7. `gap_ahead` (`0.0682s`)

### 2. Calibrated Safety Car / VSC Classifier
- **Calibration:** Platt scaling (`sigmoid`) over standardized regularized logistic classifier across 1,362 train / 681 held-out test race-laps.
- **Measured Metrics:** Brier Score `0.05005` (baseline `0.05011`, positive Brier Skill Score `+0.0013`), Log-Loss `0.20559`, ROC-AUC `0.5977`.

### 3. Reinforcement Learning (`MaskablePPO`) vs Baselines (100-Seed Evaluation)
Trained for `120,000` timesteps on randomized `F1RaceEnv` episodes with FIA two-compound action masking (`action_masks()`), dirty-air wake penalties, dry-to-Intermediate rain crossovers, and stochastic Safety Cars:

| Strategy | Mean Race Time (100 seeds) | vs Fixed 1-Stop | FIA 2-Compound Compliance |
| :--- | :---: | :---: | :---: |
| **DP Optimal (Oracle)** | `5245.032s` | `-9.466s` | `100.0%` |
| **Fixed 2-Stop** | `5253.541s` | `-0.957s` | `100.0%` |
| **MaskablePPO (RL)** | `5253.966s` | **`-0.532s` (faster)** | **`100.0%`** |
| **Fixed 1-Stop** | `5254.498s` | `0.000s` | `100.0%` |

---

## Zero-Login Data Pipeline & Leakage Prevention

- **OpenF1 (`https://api.openf1.org/v1/`):** Sliding-window rate-limited client (`<= 2.5 req/s`, `<= 28 req/min`) pulling `sessions`, `laps`, `stints`, `pit`, `weather`, `race_control`, `intervals`, and `drivers` for 2023+ seasons.
- **Jolpica-F1 (`https://api.jolpi.ca/ergast/f1/`):** Custom `User-Agent` Ergast-compatible client for race results, constructor standings, and pit stops.
- **Offline / CI Fallback:** Deterministic physics-consistent multi-season generator (`sample_generator.py`) guarantees offline execution and reproducible `pytest` runs even if external APIs rate-limit.
- **Leakage Controls:**
  - `constructor_pace_offset` and `rolling_3race_upgrade_delta` are computed strictly via `.shift(1)` on **prior** race weekends.
  - All train/validation/test splits group strictly by `race_weekend_id` or chronological season holdout (verified by unit tests in `backend/tests/test_features.py`).

---

## REST API Reference (FastAPI)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health, loaded model status, and key metric summary |
| `GET` | `/api/metrics` | Full measured `reports/metrics.json`, circuit specs, and SHAP values |
| `POST` | `/api/predict/lap-time` | LightGBM, XGBoost, and ensemble lap-time & degradation slope prediction |
| `POST` | `/api/predict/tyre-deg` | Multi-compound degradation curves, dirty-air penalty, and SHAP attributions |
| `POST` | `/api/predict/safety-car` | Calibrated lap & remaining-race Safety Car / VSC probabilities |
| `POST` | `/api/simulate/strategy` | Head-to-head MaskablePPO vs DP Optimal vs Fixed 1-Stop & 2-Stop |
| `POST` | `/api/simulate/what-if` | "What-If Safety Car on Lap X" reactive pit-call evaluation (`BOX_UNDER_SC` vs `STAY_OUT`) |
| `POST` | `/api/simulate/next-race` | 100-seed Monte Carlo pre-race planner returning Top 3 strategies & finish distribution |
| `GET` | `/api/constructors/standings` | Enriched standings with Chassis, PU, Works/Customer, Pit Avg, DNF rate, FIA ATR % |
| `POST` | `/api/constructors/projection` | Monte Carlo Constructors' & Drivers' Championship win odds and P10–P90 points |
| `GET` | `/api/constructors/development` | In-season rolling 3-race upgrade pace delta trajectories (2025 vs 2026) |

---

## Quick Start

### Local Development (Windows / Linux / macOS)

```bash
# 1. Backend setup (Python 3.12 recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Unix: source .venv/bin/activate
pip install -r backend/requirements.txt

# 2. Build dataset, train supervised models & MaskablePPO RL agent
PYTHONPATH=backend python -m src.data.build_dataset --offline
PYTHONPATH=backend python -m src.models.train_all
PYTHONPATH=backend python -m src.rl.train_ppo

# 3. Run backend tests
PYTHONPATH=backend pytest backend/tests -v

# 4. Launch FastAPI backend (http://localhost:8000/docs)
PYTHONPATH=backend uvicorn app.main:app --reload --port 8000
```

In a second terminal:

```bash
# 5. Launch Next.js 15 frontend (http://localhost:3000)
cd frontend
npm install
npm run dev
```

### Docker Compose

```bash
docker compose up --build
```

- Frontend Pit Wall: `http://localhost:3000`
- FastAPI Swagger Docs: `http://localhost:8000/docs`

---

## License

MIT License — see [LICENSE](LICENSE).
