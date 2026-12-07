<p align="center">
  <img src="docs/architecture.svg" alt="Formula-1 Pit Strategist System Architecture" width="100%" />
</p>

# Formula-1 Pit Strategist

[![Backend Pytest](https://img.shields.io/badge/pytest-23%2F23%20passed-22C55E?style=flat-square)](#5-verification--test-suite-status)
[![Next.js 15](https://img.shields.io/badge/Next.js%2015-8%20App%20Router%20Pages-090B10?style=flat-square)](#system-architecture)
[![FastAPI](https://img.shields.io/badge/FastAPI-Pydantic%20v2-E10600?style=flat-square)](#rest-api-endpoints)
[![Data](https://img.shields.io/badge/F1%20Data-2018--2026%20(212%2C200%20Laps)-38BDF8?style=flat-square)](#1-supervised-ml--calibration-2026-season-holdout)
[![License: MIT](https://img.shields.io/badge/License-MIT%20%2F%20CC%20BY--NC--SA%204.0-F59E0B?style=flat-square)](#academic-references--data-attribution)

A decoupled, full-stack Formula 1 strategy, aerodynamics/thermal surrogate, stochastic optimization, and computer vision platform built with **FastAPI (Python 3.12)** and **Next.js 15 (TypeScript, Tailwind CSS, Recharts)**. Trained and evaluated on **212,200 real Formula 1 laps (2018–2026, 193 races, 33 circuits)** with strict **2026 season holdout** validation, **11-team 2026 grid support (including Audi & Cadillac)**, **30-seed metaheuristic statistical benchmarking**, and **selective-abstention onboard computer vision**.

---

## System Architecture

### End-to-End Pipeline & Parallel Intelligence Engines

```mermaid
flowchart TB
    subgraph ING["1. Zero-Login Data Ingestion"]
        D1["Kaggle 1950-2026<br/>12 Jolpica/Ergast CSVs"]
        D2["Race Events Dataset<br/>Real SC / VSC / Red Flags"]
        D3["OpenF1 v1 + Jolpica Live API<br/>+ Offline Physics Generator"]
        BD["build_dataset.py<br/>212,200 Real Laps · 193 Races<br/>data/processed/*.parquet"]
        D1 --> BD
        D2 --> BD
        D3 --> BD
    end

    subgraph FEAT["2. Feature Engineering & Leakage-Free Splits"]
        ENG["engineering.py<br/>Clean-Lap Filter (165,629 laps) · fuel_proxy · tyre_age<br/>gap_ahead · LapTimeDelta (Saturday Pole Anchor)<br/>street_circuit · reg_era (2018-21 / 2022-25 / 2026)<br/>Strict Holdout: Train <= 2025 | Test == 2026"]
    end

    BD --> ENG

    subgraph ENG_ML["3A. Predictive ML"]
        ML1["LightGBM + XGBoost<br/>Lap-Time & Deg Ensemble<br/>TreeExplainer SHAP"]
        ML2["Platt-Calibrated Classifier<br/>SC / VSC / Red Flag<br/>Brier & ROC-AUC"]
    end

    subgraph ENG_RL["3B. RL & Race Simulation"]
        RL1["F1RaceEnv (Gymnasium)<br/>FIA 2-Compound action_masks()"]
        RL2["MaskablePPO vs DP / 1-Stop / 2-Stop<br/>+ 11-Team 2026 WCC Monte Carlo"]
        RL1 --> RL2
    end

    subgraph ENG_OPT["3C. QSS Aero & Soft Computing"]
        AERO["QSS Lap Sim + PU Thermal ODE<br/>2018-25 DRS vs 2026 Active Aero"]
        OPT["F1Problem (Deb Feasibility + CRN)<br/>GA · PSO · ABC · DE · CMA-ES vs Exact DP<br/>30 Seeds · Wilcoxon + Holm Correction"]
        AERO --> OPT
    end

    subgraph ENG_CV["3D. Onboard CV & Sensor Fusion"]
        CV1["Frame Quality Gate<br/>Laplacian Blur · FFT Streak<br/>Exposure · Spray/Occlusion"]
        CV2["Selective Abstention Gate<br/>Wing State · MC Curvature (scale_unknown)<br/>Farneback Flow Phase & Late Fusion"]
        CV1 --> CV2
    end

    ENG --> ML1
    ENG --> ML2
    ENG --> RL1
    ENG --> AERO

    subgraph SERV["4. Serving Layer & Pit-Wall UI"]
        API["FastAPI Backend (Pydantic v2 · Explicit CORS)<br/>/api/predict · /api/simulate · /api/constructors<br/>/api/aero · /api/optimization · /api/vision"]
        UI["Next.js 15 App Router Pit-Wall UI (8 Pages)<br/>/ · /strategy · /telemetry · /aero<br/>/optimization · /vision · /planner · /constructors"]
        API --> UI
    end

    ML1 --> API
    ML2 --> API
    RL2 --> API
    OPT --> API
    CV2 --> API
```

### Runtime Request & Telemetry Execution Workflow

```mermaid
sequenceDiagram
    actor Engineer as Race Engineer (Browser)
    participant UI as Next.js 15 Pit-Wall UI
    participant API as FastAPI Router + Pydantic v2
    participant Core as ML / RL / QSS / Opt / CV Engine

    Engineer->>UI: Select circuit, drag "What-If SC Lap X", adjust Aero sliders, or upload frame
    UI->>API: Typed JSON POST (/api/simulate/what-if, /api/aero/lapsim, /api/vision/analyze)
    API->>API: Validate request bounds & era schema (Pydantic v2)
    alt Strategy / What-If Simulation
        API->>Core: Roll out MaskablePPO (with action_masks) + DP Optimal + 1-Stop/2-Stop
    else QSS Aero/Thermal or Soft Computing
        API->>Core: Integrate QSS forward/backward speed pass + PU thermal ODE (or Deb/CRN search)
    else Computer Vision Frame Analysis
        API->>Core: Quality Gate (blur/FFT/glare/spray) -> Abstain OR Wing + MC Curvature + Optical Flow
    end
    Core-->>API: Structured telemetry, uncertainty bands, feasibility & unobservables
    API-->>UI: Typed JSON response (CORS verified)
    UI-->>Engineer: Render Recharts traces, StintTimeline, ECDF/Pareto plots, or ABSTAINED banner
```

### Node-by-Node Breakdown

| Pipeline Stage | Module Path | Input | Core Logic | Output |
| :--- | :--- | :--- | :--- | :--- |
| **Kaggle Sync** | `backend/src/data/download_kaggle.py` | Kaggle dataset handles | Downloads `f1_1950_2026` + `race_events` via `kagglehub` into gitignored `data/raw/kaggle/` | 20 local CSV/JSON files |
| **Historical Loader** | `backend/src/data/kaggle_loader.py` | 12 Ergast/Jolpica CSVs + SC/VSC/RF tables | Joins by `driverRef`/`constructorRef`/`circuitRef`; reconstructs `stint_number`, `tyre_age`, `gap_ahead`, real pit losses & mechanical DNF rates | `212,200` laps (2018–2026) + `real_circuit_telemetry.json` |
| **Feature & Split** | `backend/src/features/engineering.py` | Raw lap DataFrame | Clean-lap filter, `fuel_proxy`, Saturday pole anchor, lagged 3-race upgrade deltas, `reg_era`, strict `2026` holdout & `GroupKFold` | `f1_laps_features.parquet` (`165,629` clean laps) |
| **Lap-Time ML** | `backend/src/models/lap_time_model.py` | Clean training laps (`<= 2025`) | LightGBM + XGBoost 50/50 ensemble + `TreeExplainer` SHAP on held-out 2026 laps | `lap_time_bundle.joblib` + MAE/RMSE/R²/SHAP |
| **Safety Car ML** | `backend/src/models/safety_car_model.py` | Race-lap table (`10,356` train / `1,219` test) | Regularized logistic base + 5-fold Platt (`sigmoid`) calibration with lagged circuit SC prior | `safety_car_bundle.joblib` + Brier/ROC-AUC |
| **RL & Baselines** | `backend/src/simulation/race_env.py`, `backend/src/rl/train_ppo.py` | Real circuit pit losses & SC rates | Gymnasium `F1RaceEnv` with FIA 2-compound `action_masks()`, `MaskablePPO` (120k steps), DP & fixed baselines | `ppo_pit_strategist.zip` + 100-seed benchmark |
| **Constructors MC** | `backend/src/simulation/constructors_sim.py` | Real 2025 (10-team) & 2026 (11-team) priors | Monte Carlo WCC/WDC simulation with Audi & Cadillac, DNF rates, pit-stop avg & FIA ATR aero spread (`70% -> 120%`) | Championship odds, P10–P90 bands, upgrade curves |
| **QSS Aero/Thermal** | `backend/src/aero/{params,polar,qss_lapsim,thermal}.py` | `theta_f`, `theta_r`, `eta_c`, `alpha`, era, circuit | Era-keyed aero polar, forward/backward QSS speed trace, 3-lap cyclic lumped PU thermal ODE (`max T <= T_lim`) | Speed/temp traces, `delta_t_aero_sec`, thermal margin |
| **Soft Computing** | `backend/src/optimization/{problem,constraints,ga,pso,abc,baselines,stats,runner}.py` | 9-D aero+pit vector, 12 CRN SC scenarios | Equal-budget (180 evals, 30 seeds) GA, PSO, ABC, DE, CMA-ES, Random with Deb feasibility rules vs. exact DP + Wilcoxon/Holm | `reports/optimization_benchmark.json` (ECDF, Pareto, stats) |
| **CV & Fusion** | `backend/src/cv/{quality,abstain,wing_state,line_curvature,corner_phase,fusion}.py` | Onboard RGB frame (or synthetic demo pair) | Blur/FFT/glare/spray gate -> abstention -> era wing state, MC FOV curvature (`scale_unknown=true`), Farnebäck optical flow & late fusion | `reports/vision_eval.json` + `/api/vision/analyze` |
| **API & Pit-Wall UI** | `backend/app/main.py`, `frontend/src/app/*` | HTTP JSON requests & user controls | Lifespan model loader, explicit CORS, Pydantic v2 validation -> 8 Next.js 15 dark telemetry dashboards | Live interactive web application |

---

## Real Measured Results

Every number below is read verbatim from `reports/metrics.json`, `reports/optimization_benchmark.json`, and `reports/vision_eval.json`.

### 1. Supervised ML & Calibration (2026 Season Holdout)

- **Data Source:** `kaggle_1950_2026_plus_race_events` (`212,200` total laps, `165,629` clean laps, `193` race weekends, `33` circuits, `13,627` SC / `4,142` VSC / `540` Red Flag laps).
- **Split Protocol:** Strict chronological holdout (`train <= 2025`: `148,192` clean laps across `169` weekends; `test == 2026`: `17,437` clean laps across `19` weekends) + 5-fold `GroupKFold` grouped by `race_weekend_id`.

| Model | 2026 MAE (s) | 2026 RMSE (s) | 2026 R² (Delta) | 2026 R² (Lap Time) | 5-Fold GroupKFold MAE (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | `1.2214` | `1.4959` | `0.4593` | `0.9814` | `1.1191` |
| **XGBoost** | `1.2000` | `1.4756` | `0.4738` | `0.9819` | `1.1430` |
| **50/50 Ensemble** | **`1.2010`** | **`1.4665`** | **`0.4804`** | **`0.9822`** | — |

**Top SHAP Features (`TreeExplainer`, mean `|SHAP|` on held-out 2026 laps):**
`circuit_base_pace` (`0.71431s`) · `fuel_proxy` (`0.55747s`) · `quali_pace_delta` (`0.48778s`) · `track_temp_delta` (`0.31777s`) · `constructor_pace_offset` (`0.26572s`) · `air_temp` (`0.23272s`) · `humidity` (`0.18065s`) · `track_temp` (`0.17995s`) · `reg_era_id` (`0.15783s`) · `tyre_age` (`0.13677s`).

**Platt-Calibrated Safety Car / VSC / Red Flag Classifier (`train <= 2025`: `10,356` race-laps, `test == 2026`: `1,219` race-laps, positive rate `11.48%`):**

| Metric | Measured (2026 Holdout) | Reference / Note |
| :--- | :---: | :--- |
| **Brier Score** | **`0.08278`** | Climatology baseline: `0.10252` |
| **Brier Skill Score** | **`+0.1926`** | 19.3% Brier reduction over baseline |
| **Log-Loss** | **`0.29271`** | 5-fold Platt (`sigmoid`) calibration |
| **ROC-AUC** | **`0.8170`** | Evaluated on unseen 2026 race-laps |

---

### 2. Reinforcement Learning Benchmark (100 Seeds)

Evaluated over `100` stochastic race seeds parameterized with real Kaggle 2018–2026 circuit pit-lane losses and SC rates (`120,000` training timesteps for `MaskablePPO`):

| Strategy | Mean Race Time (s) | Delta vs. Fixed 1-Stop (s) | Gap vs. DP Optimal (s) | FIA 2-Compound Compliance |
| :--- | :---: | :---: | :---: | :---: |
| **DP Optimal (Oracle)** | `5258.738` | `-7.751` | `0.000` | `100.0%` |
| **Fixed 1-Stop** | `5266.489` | `0.000` | `+7.751` | `100.0%` |
| **Fixed 2-Stop** | `5269.235` | `+2.746` | `+10.497` | `100.0%` |
| **MaskablePPO (RL)** | `5275.766` | `+9.277` | `+17.028` | **`100.0%`** |

*(Win rates across 100 seeds: `22%` vs. Fixed 1-Stop, `26%` vs. Fixed 2-Stop, `8%` vs. Best Fixed; zero-lookahead RL trails full-race DP oracle while strictly maintaining 100% FIA two-compound legality via `action_masks()`.)*

---

### 3. Soft Computing Optimization Benchmark (30 Seeds, CRN, 180 Evals, Deb Feasibility)

- **Problem:** 9-D joint aero-thermal + pit strategy on **Bahrain International Circuit (`2026`)**, optimizing $F(\mathbf{x}) = \mathbb{E}_\omega[T_{\text{race}}] + 0.15 \cdot \text{CVaR}_{0.9}[T_{\text{race}}]$ across `12` shared **Common Random Numbers (CRN)** Safety Car scenarios under **Deb's parameter-free feasibility rules**.
- **Exact DP Ground Truth:** $F^* = 5478.5690\text{s}$ ($\mathbb{E}[T] = 5475.4992\text{s}$, $\text{CVaR}_{0.9} = 5495.9643\text{s}$, peak PU temp $115.8^\circ\text{C}$, margin $+0.20^\circ\text{C}$, 1-stop `HARD -> MEDIUM` on Lap 33).

| Algorithm | Feasible % | Median $F(\mathbf{x})$ (s) | IQR (s) | Median DP Gap (s) | Median DP Gap (%) | Median Thermal Margin | Holm $p_{\text{adj}}$ vs. Winner |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PSO (Winner)** | `100%` | **`5484.5356`** | **`3.3233`** | **`+5.9666`** | `0.1089%` | `+1.60°C` | `REF` |
| **DE** | `100%` | `5492.6154` | `14.3061` | `+14.0463` | `0.2564%` | `+6.71°C` | `0.000007 *` |
| **CMA-ES** | `100%` | `5494.4815` | `9.6474` | `+15.9125` | `0.2904%` | `+9.50°C` | `< 1e-6 *` |
| **GA** | `100%` | `5525.1587` | `28.3807` | `+46.5897` | `0.8504%` | `+13.56°C` | `< 1e-6 *` |
| **ABC** | `100%` | `5536.6587` | `21.2556` | `+58.0897` | `1.0603%` | `+10.39°C` | `< 1e-6 *` |
| **Random** | `100%` | `5536.8695` | `15.1612` | `+58.3005` | `1.0642%` | `+13.04°C` | `< 1e-6 *` |

*(Best single metaheuristic seed: **PSO seed 26** reached `5479.1439s`, within `+0.5749s` of exact DP with `+1.66°C` thermal margin. `*` denotes statistical significance at $\alpha = 0.05$ after two-sided Wilcoxon signed-rank test with Holm-Bonferroni correction.)*

---

### 4. Computer Vision Quality-Gate & 3-Way Sensor-Fusion Ablation (`n = 240`)

- **Selective Prediction Gate (`quality_threshold = 0.52`):**
  - **Coverage:** `76.25%` (`183/240` accepted) · **Abstention Rate:** `23.75%` (`57/240` abstained)
  - **Overall Image-Only Accuracy (100% coverage):** `82.5%` -> **Selective Accuracy (accepted frames):** **`100.0%`** (**`-17.5%` risk reduction via abstention**)
  - **Failure Modes Flagged:** `MOTION_BLUR` (`57`), `LOW_CONTRAST_WASH` (`57`), `DIRECTIONAL_STREAK` (`35`), `OVEREXPOSED_GLARE` (`21`), `SPRAY_OR_OCCLUSION` (`21`).

| Telemetry Dropout | Image-Only Acc | Telemetry-Only Acc | Quality-Gated Late Fusion Acc | Fusion Gain over Telemetry |
| :---: | :---: | :---: | :---: | :---: |
| `0%` | `82.50%` | `99.58%` | **`99.58%`** | `+0.00%` |
| `20%` | `82.50%` | `85.00%` | **`93.75%`** | **`+8.75%`** |
| `40%` | `82.50%` | `74.58%` | **`90.83%`** | **`+16.25%`** |

---

### 5. Verification & Test Suite Status

| Check | Scope | Result |
| :--- | :--- | :--- |
| **Backend `pytest -v`** | 7 test modules (`test_aero`, `test_api`, `test_features`, `test_models`, `test_optimization`, `test_simulation`, `test_vision`) | **23 / 23 passed** (`57.42s`) |
| **Frontend `npx tsc --noEmit`** | Strict TypeScript check across `lib/`, `components/`, and `app/` | **0 errors** |
| **Frontend `npm run build`** | Next.js 15 production build across all 8 routes (`/`, `/strategy`, `/telemetry`, `/aero`, `/optimization`, `/vision`, `/planner`, `/constructors`) | **Clean build (8/8 routes)** |

---

## REST API Endpoints

Explicit CORS configured for `http://localhost:3000`, `http://127.0.0.1:3000`, and `http://localhost:3001`.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, loaded models, and 2026 holdout summary |
| `GET` | `/api/metrics` | Measured `reports/metrics.json`, real-prior circuit specs, and SHAP importances |
| `POST` | `/api/predict/lap-time` | LightGBM, XGBoost, and ensemble lap-time & tyre degradation slope |
| `POST` | `/api/predict/tyre-deg` | Compound degradation curves, dirty-air aero loss, and SHAP values |
| `POST` | `/api/predict/safety-car` | Calibrated lap & remaining-race Safety Car / VSC / Red Flag probability |
| `POST` | `/api/simulate/strategy` | Head-to-head MaskablePPO vs. DP Optimal vs. Fixed 1-Stop & 2-Stop |
| `POST` | `/api/simulate/what-if` | "What-If Safety Car on Lap X" reactive pit-call evaluation |
| `POST` | `/api/simulate/next-race` | 100-seed Monte Carlo pre-race planner (Top 3 strategies & finish distribution) |
| `GET` | `/api/constructors/standings` | 2025 (10-team) and 2026 (11-team incl. Audi & Cadillac) standings & FIA ATR % |
| `POST` | `/api/constructors/projection` | Monte Carlo WCC/WDC title odds and P10–P90 points bands |
| `GET` | `/api/constructors/development` | Rolling 3-race in-season upgrade pace delta trajectories |
| `POST` | `/api/aero/lapsim` | Era-keyed QSS speed trace, aero polar, $\Delta t_{\text{aero}}$, and PU thermal ODE |
| `POST` | `/api/optimization/run` | Live Deb-constrained GA/PSO/ABC/DE/CMA-ES benchmark against exact DP |
| `GET` | `/api/optimization/benchmark` | Saved 30-seed benchmark, convergence curves, ECDF, Pareto front & Holm p-values |
| `POST` | `/api/vision/analyze` | Frame quality gate, abstention decision, wing state, uncalibrated $\kappa$ ± CI & unobservables |
| `GET` | `/api/vision/eval` | Saved CV Risk-Coverage curve, 3-way fusion ablation & failure-mode breakdown |

---

## Honest Engineering Limitations

1. **Unobservable Internal Temperatures (RGB CV):** Visible-spectrum onboard cameras cannot measure internal ICE oil/coolant, MGU-K, Energy Store (battery), inverter, brake-disc core, or tyre subsurface carcass temperatures. Every `/api/vision/analyze` response explicitly flags these under `unobservables`.
2. **Uncalibrated Scale Ambiguity:** Without intrinsic focal-length and camera-extrinsic calibration, monocular onboard frames cannot yield metric meters. `line_curvature.py` outputs strictly normalized image curvature $\kappa_{\text{norm}}$ with Monte Carlo FOV/camera-height 95% confidence intervals and `"scale_unknown": true`.
3. **Fuel-Load Proxy & Missing Native Compound/Weather in Ergast/Jolpica CSVs:** Historical Jolpica/Ergast CSV tables do not contain true fuel mass (kg), Pirelli compound labels, or lap-by-lap ambient/track weather. Fuel burn is approximated via normalized `fuel_proxy`, wet-race outliers without weather labels are filtered via pre-race Saturday pole ratio bounds (`[0.98, 1.15]`), and compound-specific curves blend ML pace baselines with Pirelli physics when OpenF1 cache files are absent.
4. **Lumped Surrogate & Sim-to-Real Gap:** The QSS aero polar and 1-node PU thermal ODE use assumed lumped parameters calibrated to circuit speed traps/corner minima (not 3D CFD/FEA). Likewise, the CV quality-gate and fusion ablation use synthetic onboard T-cam frames; real live broadcast feeds introduce chassis vibration, halo occlusion, variable lens distortion, and codec compression artifacts.
5. **180-Evaluation Budget Nuance:** In the 30-seed metaheuristic benchmark, `budget = 180` evaluations favors fast-contracting swarm/differential methods (PSO, DE) over population-heavy evolutionary schemes (GA, ABC) and covariance-matrix adaptation (CMA-ES), which typically narrow the gap at higher budgets ($> 1000$ evals) on continuous subspaces.

---

## Academic References & Data Attribution

- **Thomas, A. et al. (2026).** Predictive modeling and strategy optimization in Formula 1 motorsport analytics. *Machine Learning*.
- **Cappello, L. & Hoegh, A. (2026).** Bayesian and stochastic race-strategy modeling under Safety Car uncertainty in Formula 1.
- **Heine, O. F. C. & Thraves, C. (2023).** Dynamic programming and simulation-optimization for Formula 1 race strategy. *Journal of Quantitative Analysis in Sports*.
- **Heilmeier, A., Graf, M., Betz, J., & Lienkamp, M. (2020).** Application of Monte Carlo methods to consider probabilistic effects in a race simulation for circuit motorsport. *Applied Sciences*, 10(12), 4229.
- **Huang, S. & Ontañón, S. (2022).** A closer look at invalid action masking in policy gradient algorithms. *Proceedings of FLAIRS-35*.
- **Lundberg, S. M. et al. (2020).** From local explanations to global understanding with explainable AI for trees (`TreeExplainer` SHAP). *Nature Machine Intelligence*, 2(1), 56–67.
- **Deb, K. (2000).** An efficient constraint handling method for genetic algorithms. *Computer Methods in Applied Mechanics and Engineering*, 186(2-4), 311–338.

### Data Attribution
- Historical Formula 1 championship tables (1950–2026) are derived from **Jolpica-F1** (Ergast-compatible community archive), licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** — https://creativecommons.org/licenses/by-nc-sa/4.0/.
- Kaggle datasets ingested via `kagglehub`: `samuelpombourcq/formula-1-world-championship-1950-2026` and `jtrotman/formula-1-race-events`.

---

## Quick Start

### Run Locally (Backend + Frontend)

```powershell
# 1. Backend environment (Python 3.12)
python -m venv .venv
.\.venv\Scripts\activate
pip install -r backend/requirements.txt

# 2. Download Kaggle datasets (gitignored under data/raw/kaggle/) & build 2018-2026 dataset
$env:PYTHONPATH="backend"
python -m src.data.download_kaggle
python -m src.data.build_dataset

# 3. Train ML/RL models & run Soft Computing + CV benchmarks
python -m src.models.train_all
python -m src.rl.train_ppo
python -m src.optimization.runner --circuit bahrain --era 2026 --budget 180 --seeds 30
python -m src.cv.fusion

# 4. Run full test suite (23/23 tests)
pytest backend/tests -v

# 5. Start FastAPI server (http://localhost:8000/docs)
uvicorn app.main:app --reload --port 8000
```

In a second terminal:

```powershell
# 6. Start Next.js 15 Pit-Wall UI (http://localhost:3000)
cd frontend
npm install
npm run dev
```

### Docker Compose

```bash
docker compose up --build
```

- Pit-Wall UI: `http://localhost:3000`
- FastAPI Swagger UI: `http://localhost:8000/docs`

---

## License

Source code is licensed under the [MIT License](LICENSE). Historical F1 tables via Jolpica-F1 are attributed under **CC BY-NC-SA 4.0**.
