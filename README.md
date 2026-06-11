# Market Fear & Greed Classifier

> Predicts stock market sentiment (Fear / Stable / Greed) and VIX volatility from multi-asset financial data, backed by a full MLOps pipeline spanning feature store, AutoML, cloud deployment, and continuous monitoring.

**Team:** Jason Huang · Jazil Kalim · Gabriella Li · Sami Naeem

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![DVC](https://img.shields.io/badge/DVC-Data%20Versioning-945DD5)
![Evidently](https://img.shields.io/badge/Evidently-Monitoring-red)
![GCP](https://img.shields.io/badge/GCP-Vertex%20AI-4285F4)
![FLAML](https://img.shields.io/badge/FLAML-AutoML-orange)

---

## Overview

The **Market Fear & Greed Classifier** translates raw financial market data into actionable sentiment labels. Using the CBOE Volatility Index (VIX) as a proxy for market anxiety, the system classifies each trading day into one of three regimes:

| Zone | Condition | Interpretation |
|------|-----------|----------------|
| **Fear** | VIX > μ + σ (> 24.76) | Elevated uncertainty, risk-off environment |
| **Stable** | μ − σ ≤ VIX ≤ μ + σ | Normal market conditions |
| **Greed** | VIX < μ − σ (< 13.91) | Low volatility, risk-on environment |

The best model (V3 Random Forest) achieves **91.4% classification accuracy** and **R² = 0.39** on VIX regression using 50 engineered features. The project's primary contribution is the end-to-end MLOps infrastructure — feature versioning, automated model selection, drift monitoring, and live cloud deployment — that makes this classifier reproducible and production-ready.

---

## Project Pipeline

![Project Pipeline](presentation_screenshots/slide_07.png)

| Step | Stage | Tools |
|------|-------|-------|
| 1 | Data ingestion & preparation | Finance API, Alpha Vantage, FRED API |
| 2 | Target engineering (VIX → Sentiment) | Pandas, statistical thresholds |
| 3 | Data versioning + Feature Store | DVC, GCP Cloud Storage, BigQuery |
| 4 | Model training & evaluation | scikit-learn, XGBoost, HGB |
| 5 | AutoML selection | FLAML, Google Vertex AI |
| 6 | Model monitoring | Evidently AI |

---

## Data

### Sources

Data is collected from three APIs covering five asset classes and four macroeconomic indicators:

| Category | Assets / Indicators |
|----------|-------------------|
| **Equity Markets** (Finance API, Alpha Vantage) | S&P 500 (SPY), NASDAQ 100 (QQQ) |
| **Commodities** (Alpha Vantage) | Gold (GLD) |
| **Fixed Income** (FRED) | Treasury Bonds (TLT), High Yield Bonds (HYG), Credit Spread |
| **Macroeconomic** (FRED) | CPI (CPIAUCSL), Housing Starts (HOUST), Michigan Consumer Sentiment (UMCSENT) |
| **Volatility** | CBOE VIX (target variable) |

Each asset provides Price, Volatility, and Volume fields, yielding ~20 raw columns before feature engineering.

### Exploratory Data Analysis

**Feature correlations** reveal strong co-movement within equity (SPY/QQQ) and bond (TLT/HYG) clusters, while VIX shows the expected negative relationship with equity prices:

![EDA Feature Correlations](presentation_screenshots/slide_04.png)

**VIX distribution** is right-skewed with a long tail toward fear events. Statistical thresholds (μ = 19.33, σ = 5.43) define the three sentiment zones:

![VIX Distribution](presentation_screenshots/slide_05.png)

---

## Sentiment Classification

VIX is used to derive a categorical `Market_Sentiment` target using statistical thresholds computed from the training set:

```
Fear:   VIX > μ + σ  →  VIX > 24.76
Stable: μ − σ ≤ VIX ≤ μ + σ  →  13.91 ≤ VIX ≤ 24.76
Greed:  VIX < μ − σ  →  VIX < 13.91
```

The dataset is class-imbalanced: most days are **Stable**, with Fear and Greed events being comparatively rare. This is reflected in the per-class F1 scores (Fear: 0.72, Stable: 0.95, Greed: 0.31 on V3).

![Sentiment Zones](artifacts/vix_distribution_sentiment_zones.png)

---

## Feature Engineering

Three progressively richer feature sets are constructed and stored in the feature store:

![Feature Engineering Versions](presentation_screenshots/slide_09.png)

| Version | Features | Description |
|---------|----------|-------------|
| **V1** | 20 | Percentage daily returns for each asset (price normalized; VIX excluded to prevent leakage) |
| **V2** | 30 | V1 + 7-day and 30-day moving averages on price columns to smooth daily noise |
| **V3** | 50 | V2 + cross-asset price/volume ratios to capture relative strength signals |

All splits are **chronological** (80% train / 20% test) to respect temporal order and avoid look-ahead bias.

---

## MLOps Infrastructure

### 1. Feature Store

Features are versioned and stored as Parquet files locally and synced to GCP Cloud Storage. A BigQuery table acts as the feature registry, tracking metadata (version, feature count, timestamp, sample features) for each run.

![Feature Store Output](presentation_screenshots/slide_10.png)

**Key files:** `feature_store_setup.py` (local), `gcp_feature_store.py` (GCP-backed)

- Loads base dataset, applies V1/V2/V3 transformations, saves to `feature_store/`
- Each feature set includes a JSON metadata sidecar (schema, split sizes, feature names)
- GCP variant uploads to `gs://mlo-project-finance-indicator-ml-data/` and registers in BigQuery `fear_greed_ml.feature_registry`

### 2. Data Versioning (DVC)

DVC tracks three large artifacts that are excluded from git:

```
data.dvc          →  data/ (train/test splits, holdout sets)
feature_store.dvc →  feature_store/ (parquet feature files)
models.dvc        →  models/ (trained model joblib files)
```

Pipeline configuration lives in `params.yaml` — DVC ensures every experiment can be reproduced from a known data state.

### 3. AutoML (FLAML + Vertex AI)

**Local AutoML** (`automl_integration.py`) runs two complementary search strategies:

- **sklearn sweep** — Random Forest, Logistic Regression, MLP, SVM with cross-validation
- **FLAML search** — LightGBM, XGBoost, Random Forest with a 300-second time budget

Both classification (Market Sentiment) and regression (VIX value) tasks are run for each feature version (V1/V2/V3), yielding 12 experiments total. Results are saved as timestamped JSON files in `results/`.

![AutoML Performance Analysis](results/integrated_automl_analysis_20250820_193543.png)

**Vertex AI Model Registry** stores trained model artifacts (XGBoost, RandomForest V3) with automated versioning and metadata in GCP Cloud Storage. RandomForest V3 was selected for production (R² = 0.94 validation, R² = 0.39 test).

![Vertex AI Model Registry](presentation_screenshots/slide_18.png)

### 4. Model Monitoring (Evidently)

Evidently monitors for **data drift** and **model performance degradation** by comparing the original holdout set against a newer holdout set:

![Model Monitoring Dashboard](monitoring/monitoring_dashboard_20250821_205643.png)

**Drift detection** uses Kolmogorov-Smirnov and Mann-Whitney U tests across all features. If VIX distribution shifts significantly, the sentiment zone thresholds (μ, σ) become stale and trigger retraining.

**Key files:** `evidently_monitoring.py` (full Evidently suite), `evidently_monitoring_v2.py` (v0.7.11-compatible with manual KS/Mann-Whitney fallback)

Outputs saved to `monitoring/`:
- `drift_analysis_*.json` — per-feature drift scores and test p-values
- `model_evaluation_*.json` — accuracy, R², RMSE on new holdout
- `monitoring_dashboard_*.png` — visual summary dashboard

### 5. Cloud Deployment (Vertex AI)

The production model is served via a **Vertex AI endpoint** with:

- **Endpoint ID:** `2718418254862221312`
- **Machine type:** `n1-standard-2` with auto-scaling (1–3 replicas)
- **Deployment strategy:** Blue-green with zero-downtime updates and A/B traffic splitting
- **Serving container:** `sklearn-cpu` optimised for Random Forest
- **REST API:** `/predict` and `/health` endpoints with < 100ms response time

![Vertex AI Deployment](presentation_screenshots/slide_19.png)

**Key files in `deployment_vertexai/`:**
```
deploy_endpoint.py   — creates/updates the Vertex AI endpoint
upload_model.py      — packages and uploads model artifacts to GCS
setup_monitoring.py  — configures Vertex AI model monitoring
test_endpoint.py     — validates the live endpoint
deploy.sh            — one-command deployment script
DEPLOYMENT_GUIDE.md  — full step-by-step deployment instructions
```

---

## Model Performance

### Classification — Market Sentiment (Fear / Stable / Greed)

| Version | Features | Best Model | Test Accuracy | Notes |
|---------|----------|------------|---------------|-------|
| V1 | 20 | Random Forest (sklearn) | 64.5% | Baseline — returns only |
| V2 | 30 | LightGBM (FLAML) | 86.4% | +22pp from moving averages |
| **V3** | **50** | **Random Forest (sklearn)** | **91.4%** | Best — ratios add further signal |

### Regression — VIX Level Prediction

| Version | Features | Best Model | Test R² | Notes |
|---------|----------|------------|---------|-------|
| V1 | 20 | Random Forest (sklearn) | 0.21 | Weak signal from returns alone |
| V2 | 30 | Random Forest (sklearn) | 0.30 | Moving averages stabilise predictions |
| **V3** | **50** | **Random Forest (sklearn)** | **0.39** | Best — still limited in Fear zone |

**sklearn won 5/6 experiments (83.3%); FLAML won V2 classification.**

### V3 Model Evaluation (Best Model)

![V3 Model Evaluation](presentation_screenshots/slide_13.png)

- Predictions align well in **Greed & Stable** zones (low MAE/RMSE)
- **Fear zone** shows the largest errors — extreme volatility spikes are inherently hard to predict
- Calibration curve indicates systematic underestimation at high VIX values

**Feature importance (V3):**

![Feature Importance V3](artifacts/feat_importance_best_v3_histgradientboostingregressor.png)

---

## Project Structure

```
Market-Fear-Greed-Indicator/
├── README.md
├── requirements.txt
├── params.yaml                # DVC pipeline config (splits, features, hyperparams)
├── data.dvc                   # DVC pointer → data/
├── feature_store.dvc          # DVC pointer → feature_store/
├── models.dvc                 # DVC pointer → models/
├── Data.csv                   # Original raw dataset
├── Data_new.csv               # Updated raw dataset
│
├── notebooks/                 # Jupyter notebooks (run in order)
│   ├── 1. Market_Fear_Greed_Indicator_Model.ipynb   # EDA, HGB baseline, evaluation plots
│   ├── 2. FearGreed_Featurestore_AutoML.ipynb        # Feature store + AutoML experiments
│   └── 3. Evidently_Monitoring_Dashboard.ipynb       # Drift reports and monitoring
│
├── src/                       # Python source modules
│   ├── feature_store_setup.py     # Local feature store (V1/V2/V3 parquet + metadata)
│   ├── gcp_feature_store.py       # GCP-backed feature store (GCS + BigQuery registry)
│   ├── automl_integration.py      # sklearn + FLAML AutoML pipeline
│   ├── evidently_monitoring.py    # Evidently monitoring (full suite)
│   └── evidently_monitoring_v2.py # Evidently monitoring (v0.7.11 compatible)
│
├── artifacts/                 # Model evaluation plots (calibration, errors, hex, importance)
├── results/                   # AutoML JSON results + FLAML logs + analysis PNGs
├── monitoring/                # Drift analysis, model evaluation, dashboard PNGs
├── data/                      # Processed splits (DVC-tracked)
├── presentation_screenshots/  # Slide renders used in this README
│
└── deployment_vertexai/       # GCP Vertex AI deployment scripts and artifacts
    ├── deploy_endpoint.py
    ├── upload_model.py
    ├── setup_monitoring.py
    ├── test_endpoint.py
    ├── deploy.sh
    ├── requirements.txt
    └── DEPLOYMENT_GUIDE.md
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- GCP project with Vertex AI, Cloud Storage, and BigQuery APIs enabled (for cloud features)
- DVC installed (`pip install dvc dvc-gs`)

### Installation

```bash
git clone https://github.com/sami-naeem/Market-Fear-Greed-Indicator.git
cd Market-Fear-Greed-Indicator
pip install -r requirements.txt
```

### Running the Pipeline

Run the three notebooks in order:

```bash
# 1. EDA, feature engineering, and HGB baseline models
jupyter notebook "notebooks/1. Market_Fear_Greed_Indicator_Model.ipynb"

# 2. Feature store setup + AutoML experiments (sklearn + FLAML)
jupyter notebook "notebooks/2. FearGreed_Featurestore_AutoML.ipynb"

# 3. Evidently drift monitoring and dashboard
jupyter notebook "notebooks/3. Evidently_Monitoring_Dashboard.ipynb"
```

### Running Monitoring Standalone

```python
from evidently_monitoring_v2 import FearGreedEvidentlyMonitorV2
monitor = FearGreedEvidentlyMonitorV2()
summary = monitor.run_complete_monitoring()
```

### Deploying to Vertex AI

```bash
cd deployment_vertexai
bash deploy.sh
```

See `deployment_vertexai/DEPLOYMENT_GUIDE.md` for full GCP setup instructions.

---

## Configuration

All pipeline parameters are centralised in `params.yaml`:

```yaml
data_split:
  train_ratio: 0.8
  chronological: true      # Temporal split — no data leakage

feature_engineering:
  v1: percentage_returns   # Excludes VIX to prevent leakage
  v2: v1 + moving_averages [7, 30]
  v3: v2 + price/volume ratios

model_training:
  algorithms: [ridge_regression, random_forest, histogram_gradient_boosting]
  rf_params:  n_estimators=400, max_depth=null
  hgb_params: learning_rate=0.05, max_iter=500

target_engineering:
  method: statistical      # Thresholds = mean ± std of training VIX
  fear:   VIX > mean + std
  greed:  VIX < mean - std
  stable: mean - std ≤ VIX ≤ mean + std
```

---

## Future Work

- **Airflow DAG** — End-to-end orchestration from data ingestion to deployment and monitoring
- **A/B testing framework** — Systematic model comparison in production with traffic splitting
- **Multi-armed bandit** — Adaptive model selection based on live performance
- **Model explainability** — SHAP values for stakeholder-facing feature attribution
- **Cost analysis** — GCP billing and cost optimisation for the automated pipeline

---

## Repository

GitHub: [https://github.com/Waveorwaves/Market-Fear-Greed-Indicator](https://github.com/Waveorwaves/Market-Fear-Greed-Indicator)
