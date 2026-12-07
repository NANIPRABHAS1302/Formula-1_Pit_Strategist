# Formula-1 Pit Strategist

Production-ready, full-stack Formula 1 pit strategy, tyre degradation, calibrated Safety Car / VSC / Red Flag prediction, Reinforcement Learning (`MaskablePPO`), and Constructors' Championship Monte Carlo simulation platform — trained and evaluated on **real 2018–2026 Formula 1 World Championship data** (including the 11-team 2026 regulation era with Audi and Cadillac).

Built with a decoupled **Next.js 15 (App Router, TypeScript, Tailwind CSS, Recharts)** pit-wall frontend and a **FastAPI (Python 3.12, Pydantic v2)** ML/RL backend — zero Streamlit, zero paid/authenticated feeds.

---

## Architecture Overview

```text
Formula-1_Pit_Strategist/
├── backend/
│   ├── app/                  # FastAPI server, explicit CORS, Pydantic v2 schemas, lifespan model loader, REST routes
│   ├── src/
│   │   ├── data/             # kagglehub downloader, Kaggle 1950-2026 + race events loader, OpenF1 & Jolpica-F1 clients, offline fallback
│   │   ├── features/         # Leakage-free feature engineering (2018-2021 / 2022-2025 / 2026 reg eras) & weekend/season splits
│   │   ├── models/           # LightGBM + XGBoost lap-time regressors, TreeExplainer SHAP, Platt-calibrated SC/VSC/RF classifier
│   │   ├── simulation/       # Real-prior F1 physics, Gymnasium F1RaceEnv (with action_masks), DP/fixed baselines, 11-team 2026 Constructors MC
│   │   ├── rl/               # MaskablePPO (sb3-contrib) trainer, 100-seed benchmark, fast API inference
│   │   ├── aero/             # Era-keyed QSS aero polar, forward/backward lap simulator & lumped PU thermal ODE
│   │   ├── optimization/     # Deb-constrained GA, PSO, ABC, DE, CMA-ES, Random + exact DP reference & Wilcoxon/Holm stats
│   │   └── cv/               # Frame quality gate, abstention risk-coverage, wing state, MC curvature, optical flow & 3-way fusion ablation
│   └── tests/                # 23 pytest tests across features, Kaggle loader, models, simulation, aero, optimization, CV, and API routes
├── frontend/
│   └── src/
│       ├── app/              # 8 pages: /, /strategy, /telemetry, /aero, /optimization, /vision, /planner, /constructors
│       ├── components/       # Navbar, TyreBadge, KpiCard, StintTimeline, DegradationChart, ShapChart
│       └── lib/              # Typed FastAPI fetch client & shared TypeScript interfaces
├── config/config.yaml        # Centralized data, feature, ML, RL, and API configuration
├── data/
│   ├── raw/                  # gitignored (local Kaggle CSVs downloaded via download_kaggle.py)
│   ├── processed/            # gitignored (processed Parquet feature tables)
│   └── sample/               # Compact offline CI fixtures + real circuit/constructor telemetry priors JSON
├── reports/metrics.json      # Measured benchmark results written by train_all.py & train_ppo.py
├── docker-compose.yml        # Multi-service backend + frontend container orchestration
└── .github/workflows/ci.yml  # Automated backend pytest + frontend TypeScript/Next.js build CI
```

---

## Real 2018–2026 Measured Benchmarks (`reports/metrics.json`)

All metrics below are directly measured from `python -m src.models.train_all` and `python -m src.rl.train_ppo` on real Formula 1 data (`data_source: kaggle_1950_2026_plus_race_events`) under a **strict zero-leakage chronological season holdout** (trained on `2018–2025`, evaluated on unseen `2026` race weekends + 5-fold `GroupKFold` grouped by `race_weekend_id`).

### Dataset Summary
- **Source:** `samuelpombourcq/formula-1-world-championship-1950-2026` + `jtrotman/formula-1-race-events`
- **Modern Era Window:** 2018–2026 (`193` Grand Prix weekends across `33` circuits)
- **Lap Volume:** `212,200` real laps (`165,629` clean racing laps after filtering Lap 1, pit in/out laps, Safety Car, VSC, Red Flag, and outlier/unlabeled rainstorm laps)
- **Real Race Neutralizations Tagged:** `13,627` Safety Car laps, `4,142` VSC laps, `540` Red Flag laps

### 1. Lap-Time Regression (Strict 2026 Season Holdout)
- **Split:** `148,192` train clean laps (`2018–2025`, 169 weekends) / `17,437` test clean laps (`2026`, 19 weekends).
- **Pre-Race Anchor:** `circuit_base_pace` anchored strictly to Saturday Qualifying pole time (`pole_quali_sec * 1.088`, zero Sunday leakage), allowing clean cross-era generalization across the 2026 regulation reset and brand-new circuits (`madring`).

| Model | 2026 MAE (s) | 2026 RMSE (s) | 2026 R² (Delta) | 2026 R² (Lap Time) | 5-Fold GroupKFold MAE (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | `1.2214` | `1.4959` | `0.4593` | `0.9814` | `1.1191` |
| **XGBoost** | `1.2000` | `1.4756` | `0.4738` | `0.9819` | `1.1430` |
| **50/50 Ensemble** | **`1.2010`** | **`1.4665`** | **`0.4804`** | **`0.9822`** | — |

**Top SHAP Drivers (`TreeExplainer` on held-out 2026 laps, mean `|SHAP|` in sec/lap):**
1. `circuit_base_pace` (`0.7143s`)
2. `fuel_proxy` (`0.5575s`)
3. `quali_pace_delta` (`0.4878s`)
4. `track_temp_delta` (`0.3178s`)
5. `constructor_pace_offset` (`0.2657s`)
6. `air_temp` (`0.2327s`)
7. `humidity` (`0.1807s`)
8. `track_temp` (`0.1800s`)
9. `reg_era_id` (`0.1578s`)
10. `tyre_age` (`0.1368s`)

### 2. Calibrated Safety Car / VSC / Red Flag Classifier (Strict 2026 Holdout)
- **Split:** `10,356` train race-laps (`2018–2025`) / `1,219` test race-laps (`2026`, positive event rate `11.48%`).
- **Calibration:** Platt scaling (`sigmoid`, 5-fold CV) over standardized regularized logistic classifier with strictly lagged historical `circuit_sc_prior`.
- **Measured 2026 Metrics:**
  - **Brier Score:** `0.08278` (vs climatology baseline `0.10252` -> **Brier Skill Score `+0.1926`**)
  - **Log-Loss:** `0.29271`
  - **ROC-AUC:** **`0.8170`**

### 3. Reinforcement Learning (`MaskablePPO`) vs Baselines (100-Seed Real-Prior Benchmark)
Parameterized with real Kaggle 2018–2026 circuit pit-lane losses (`pit_stops.csv`) and real circuit SC/RF rates (`safety_cars.csv`, `red_flags.csv`), trained for `120,000` timesteps with FIA 2-compound action masking (`action_masks()`):

| Strategy | Mean Race Time (100 seeds) | Gap vs DP Optimal | FIA 2-Compound Compliance |
| :--- | :---: | :---: | :---: |
| **DP Optimal (Oracle)** | `5258.738s` | `0.000s` | `100.0%` |
| **Fixed 1-Stop** | `5266.489s` | `+7.751s` | `100.0%` |
| **Fixed 2-Stop** | `5269.235s` | `+10.497s` | `100.0%` |
| **MaskablePPO (RL)** | `5275.766s` | `+17.028s` | **`100.0%`** |

### 4. QSS Aero/Thermal Surrogate (`backend/src/aero/`)
- **Lumped Aero Polar:** $C_L = C_{L0} + a_f\theta_f + a_r\theta_r$ and $C_D = C_{D0} + k C_L^2 + c_c \eta_c^2 - \delta_{\text{DRS}}(\alpha,\text{zone},\text{era})$, parameterized separately for `2018–2025` (DRS + MGU-H) and `2026` (Active Aero straight/corner mode, no MGU-H).
- **Quasi-Steady-State Lap Solver:** Computes grip-limited corner speeds $v_{\text{corner}}(s)$, forward traction/power acceleration pass, backward braking pass, and aero delta $\Delta t_{\text{aero}}(\mathbf{x})$.
- **Lumped PU Thermal ODE:** Integrates $C_{th}\dot{T} = Q_{\text{gen}} - h_0(1+\gamma \eta_c)\rho v A_{\text{rad}}(T - T_{\text{amb}})$ to cyclic equilibrium to enforce $g_1: \max_t T(t) \le T_{\lim}$.

### 5. Soft Computing Optimization Benchmark (`reports/optimization_benchmark.json`)
- **Protocol:** Joint 9-D aero-thermal + pit-strategy vector optimizing $F(\mathbf{x}) = \mathbb{E}_\omega[T_{\text{race}}] + 0.15\cdot\text{CVaR}_{0.9}[T_{\text{race}}]$ on Bahrain (`2026`), `180` evaluations, `30` seeds, identical **Common Random Numbers (CRN)** Safety Car scenarios (`12` scenarios), **Deb's parameter-free feasibility rules**, exact **DP ground-truth reference** (`5478.5690s`, 1-stop `HARD -> MEDIUM` L33), and **Wilcoxon signed-rank + Holm-Bonferroni** correction:

| Algorithm | Feasible % | Median $F(\mathbf{x})$ (s) | IQR (s) | Median DP Gap (s) | Median DP Gap (%) | Holm $p_{\text{adj}}$ vs Winner |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PSO (Winner)** | `100%` | **`5484.5356`** | `3.3233` | **`+5.9666`** | `0.1089%` | `REF` |
| **DE** | `100%` | `5492.6154` | `14.3061` | `+14.0463` | `0.2564%` | `7.0e-6 *` |
| **CMA-ES** | `100%` | `5494.4815` | `9.6474` | `+15.9125` | `0.2904%` | `< 1e-6 *` |
| **GA** | `100%` | `5525.1587` | `28.3807` | `+46.5897` | `0.8504%` | `< 1e-6 *` |
| **ABC** | `100%` | `5536.6587` | `21.2556` | `+58.0897` | `1.0603%` | `< 1e-6 *` |
| **Random** | `100%` | `5536.8695` | `15.1612` | `+58.3005` | `1.0642%` | `< 1e-6 *` |

*(Best single PSO seed reached `5479.1439s`, within `+0.5749s` of the exact DP optimum.)*

### 6. Computer Vision Quality-Gate & 3-Way Sensor-Fusion Ablation (`reports/vision_eval.json`)
- **Quality Gate (`n = 240` frames, `threshold = 0.52`):** Computes Laplacian blur variance, directional 2D FFT streak score, exposure/glare histograms, and spray/occlusion heuristics. Abstaining on `23.75%` of degraded frames improves selective accuracy from `82.5%` -> **`100.0%`** (**`-17.5%` risk reduction**).
- **3-Way Sensor-Fusion Ablation (Image-Only vs. Telemetry-Only vs. Quality-Gated Late Fusion):**

| Telemetry Dropout | Image-Only Acc | Telemetry-Only Acc | Late Fusion Acc | Gain over Telemetry |
| :---: | :---: | :---: | :---: | :---: |
| `0%` | `82.5%` | `99.6%` | **`99.6%`** | `+0.0%` |
| `20%` | `82.5%` | `85.0%` | **`93.8%`** | **`+8.8%`** |
| `40%` | `82.5%` | `74.6%` | **`90.8%`** | **`+16.3%`** |

---

## Honest Engineering Limitations
- **Lumped Aero & Thermal Surrogates:** The QSS polar and 1-node PU thermal ODE use assumed lumped thermal capacitance/radiator coefficients calibrated to circuit speed traps and corner minima — they are not 3D CFD or multi-node powertrain FEA.
- **Uncalibrated Scale Ambiguity:** Onboard CV line curvature outputs strictly normalized image curvature $\kappa_{\text{norm}}$ with Monte Carlo FOV/camera-height uncertainty bands (`scale_unknown: true`), never metric meters.
- **RGB Unobservables:** Visible-spectrum RGB onboard cameras **cannot** measure internal ICE, MGU-K, Energy Store (battery), inverter, brake-core, or tyre carcass temperatures.
- **Sim-to-Real Gap:** The CV quality gate and fusion ablation are benchmarked on calibrated synthetic onboard T-cam frames; real live broadcast feeds introduce chassis vibration, halo occlusion, compression artifacts, and lens distortion.

---

## Data Pipeline, Caveats & Attribution

1. **Kaggle Historical F1 + Race Events (`download_kaggle.py`, `kaggle_loader.py`):**
   - Joins all 12 Ergast/Jolpica CSV tables (`races`, `results`, `qualifying`, `lap_times`, `pit_stops`, `drivers`, `constructors`, `circuits`, `status`, `driver_standings`, `constructor_standings`, `constructor_results`) strictly using `driverRef`, `constructorRef`, and `circuitRef` (no hardcoded numeric IDs).
   - Joins real Safety Car, VSC, and Red Flag deployment laps from `jtrotman/formula-1-race-events`.
   - Reconstructs `stint_number` and `tyre_age` directly from `pit_stops.csv`, `gap_ahead` from cumulative lap milliseconds, real circuit pit-lane losses from `pit_stops.csv`, mechanical DNF rates from `status.csv`, and strictly lagged 3-race constructor upgrade deltas from `qualifying.csv` + `results.csv`.
   - **Important Data Caveat:** Ergast / Jolpica-F1 CSV dumps do **not** include native Pirelli tyre compound labels or lap-by-lap weather/track temperature columns. When local OpenF1 cache Parquet files (`data/raw/openf1_cache/`) are absent, `kaggle_loader.py` tags `compound="UNKNOWN"` and uses circuit-level climate priors without leaking future laps, while compound-specific curves on `/api/predict/tyre-deg` combine the trained ML pace/degradation baseline with Pirelli compound physics deltas.
2. **Zero-Login Live APIs (`openf1_loader.py`, `jolpica_loader.py`):**
   - Rate-limited OpenF1 v1 client (`<= 2.5 req/s`, `<= 28 req/min`) and Jolpica-F1 client with custom `User-Agent`.
   - Deterministic physics fallback (`sample_generator.py`) guarantees offline/CI `pytest` execution when local raw Kaggle CSVs are not downloaded.

### Data Attribution
- Historical Formula 1 championship tables (1950–2026) are derived from **Jolpica-F1** (Ergast-compatible community archive), licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** — https://creativecommons.org/licenses/by-nc-sa/4.0/.
- Kaggle datasets used via `kagglehub`:
  - `samuelpombourcq/formula-1-world-championship-1950-2026`
  - `jtrotman/formula-1-race-events`

---

## REST API Reference (FastAPI)

Explicit CORS enabled for `http://localhost:3000`, `http://127.0.0.1:3000`, and `http://localhost:3001`.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health, loaded model flags, and key 2026 holdout metric summary |
| `GET` | `/api/metrics` | Measured `reports/metrics.json`, real-prior circuit specs, and SHAP importances |
| `POST` | `/api/predict/lap-time` | LightGBM, XGBoost, and ensemble lap-time & degradation slope prediction |
| `POST` | `/api/predict/tyre-deg` | Multi-compound degradation curves, dirty-air penalty, and SHAP attributions |
| `POST` | `/api/predict/safety-car` | Calibrated lap & remaining-race Safety Car / VSC / Red Flag probabilities |
| `POST` | `/api/simulate/strategy` | Head-to-head MaskablePPO vs DP Optimal vs Fixed 1-Stop & 2-Stop |
| `POST` | `/api/simulate/what-if` | "What-If Safety Car on Lap X" reactive pit-call evaluation (`BOX_UNDER_SC` vs `STAY_OUT`) |
| `POST` | `/api/simulate/next-race` | 100-seed Monte Carlo pre-race planner returning Top 3 strategies & finish distribution |
| `GET` | `/api/constructors/standings` | Enriched 2025 (10-team) or 2026 (11-team incl. Audi & Cadillac) standings, PU, DNF rate, FIA ATR % |
| `POST` | `/api/constructors/projection` | Monte Carlo Constructors' & Drivers' Championship win odds and P10–P90 points |
| `GET` | `/api/constructors/development` | In-season rolling 3-race upgrade pace delta trajectories (2025 vs 2026) |
| `POST` | `/api/aero/lapsim` | Era-keyed QSS speed trace, aero polar, $\Delta t_{\text{aero}}$, and lumped PU thermal ODE trace |
| `POST` | `/api/optimization/run` | Live Deb-constrained GA/PSO/ABC/DE/CMA-ES run with CRN scenarios & exact DP reference |
| `GET` | `/api/optimization/benchmark` | Saved 30-seed Soft Computing benchmark, ECDF, Pareto front & Wilcoxon/Holm statistics |
| `POST` | `/api/vision/analyze` | Frame quality gate, abstention decision, wing state, uncalibrated $\kappa$ ± CI, optical-flow phase & unobservables |
| `GET` | `/api/vision/eval` | Saved CV Risk-Coverage curve, 3-way fusion ablation table & failure-mode breakdown |

---

## Quick Start

### Local Development

```bash
# 1. Backend setup (Python 3.12 recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Unix: source .venv/bin/activate
pip install -r backend/requirements.txt

# 2. Download real 1950-2026 F1 & Race Events datasets via kagglehub (gitignored under data/raw/kaggle/)
PYTHONPATH=backend python -m src.data.download_kaggle

# 3. Build 2018-2026 Parquet dataset, train supervised ML models & MaskablePPO RL agent
PYTHONPATH=backend python -m src.data.build_dataset
PYTHONPATH=backend python -m src.models.train_all
PYTHONPATH=backend python -m src.rl.train_ppo

# 4. Run full backend test suite
PYTHONPATH=backend pytest backend/tests -v

# 5. Launch FastAPI backend (http://localhost:8000/docs)
PYTHONPATH=backend uvicorn app.main:app --reload --port 8000
```

In a second terminal:

```bash
# 6. Launch Next.js 15 frontend (http://localhost:3000)
cd frontend
npm install
npm run dev
```

### Docker Compose

```bash
docker compose up --build
```

---

## License

Code is licensed under the MIT License — see [LICENSE](LICENSE). Historical F1 dataset tables via Jolpica-F1 are attributed under **CC BY-NC-SA 4.0**.
