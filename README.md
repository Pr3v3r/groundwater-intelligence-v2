
# Groundwater Intelligence 2.0

**Machine learning for groundwater forecasting, depletion risk prediction and explainable early warning across India.**

Groundwater Intelligence is an end-to-end applied machine learning platform that forecasts seasonal groundwater levels and identifies significant annual decline events using historical environmental observations.

The platform combines large-scale data processing, gradient-boosted models, uncertainty estimation, explainable AI and an interactive prediction dashboard.

## Key Results

| Metric | Result |
|---|---:|
| Historical measurements | 1.12 million |
| Generated forecasting samples | 2.6 million |
| Historical coverage | 25 years (2000–2024) |
| Forecasting error reduction | 8–28% |
| Held-out evaluation samples | 156,108 |
| Significant decline events correctly identified | 7,572 |
| Prediction interval coverage | Approximately 90% |

All performance results are based on recorded historical evaluation, not prospective field validation.

## Problem Statement

Groundwater depletion is a major environmental and resource-management challenge in India. Traditional monitoring primarily describes historical groundwater conditions, limiting the ability to anticipate future declines.

This project investigates how machine learning can support:

- Seasonal groundwater-depth forecasting.
- Early identification of significant annual groundwater declines.
- Uncertainty-aware predictions.
- Interpretable analysis of model predictions.
- Accessible exploration through an interactive dashboard.

## Features

- **Multi-horizon forecasting:** Predict groundwater depth for the next season, two seasons ahead and the same season next year.
- **Early-warning system:** Identify potential annual groundwater declines of at least one metre.
- **Explainable AI:** Explore the factors contributing to model predictions using SHAP.
- **Uncertainty estimation:** Generate calibrated prediction intervals alongside point forecasts.
- **Interactive dashboard:** Explore forecasts, risk predictions and model explanations through Streamlit.
- **REST API:** Serve trained models through FastAPI.
- **Drift analysis:** Perform descriptive checks on input and prediction distributions.
- **Temporal evaluation:** Evaluate performance on a frozen historical test period using historical-only features.

## Model Performance

### Groundwater Forecasting

Evaluated on 156,108 horizon-specific examples from the held-out 2022–2024 temporal test period.

| Forecast Horizon | Baseline MAE (m) | Model MAE (m) | Error Reduction |
|---|---:|---:|---:|
| Next season | 2.234 | 1.609 | **28.0%** |
| Two seasons | 2.132 | 1.823 | **14.5%** |
| Same season next year | 2.134 | 1.956 | **8.4%** |

Lower mean absolute error (MAE) indicates more accurate groundwater-depth forecasts.

### Annual Decline Early Warning

The early-warning model correctly identified **7,572 of 11,857 significant annual groundwater decline events** in held-out evaluation.

| Metric | Result |
|---|---:|
| Average Precision | 0.5335 |
| ROC-AUC | 0.7049 |
| Recall | 63.86% |
| Precision | 46.93% |

A significant decline is defined as an observed annual groundwater decline of at least one metre.

### Prediction Uncertainty

Nominal 90% prediction intervals achieved empirical coverage between **89.94% and 91.05%** across the evaluated forecast horizons.

Full evaluation results, including RMSE and R², are available in [`outputs/GW6_temporal_results.json`](outputs/GW6_temporal_results.json).

## Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | LightGBM, XGBoost, scikit-learn |
| Optimization | Optuna |
| Explainability | SHAP |
| Backend | FastAPI |
| Frontend | Streamlit |
| Infrastructure | Docker, Docker Compose |
| Testing | pytest |

## System Architecture

```mermaid
flowchart TD
    A[Historical Groundwater Data] --> B[Data Cleaning and Identity Resolution]
    B --> C[Seasonal Observations]
    C --> D[Historical Feature Engineering]
    D --> E[Temporal Training and Evaluation Splits]
    E --> F[Groundwater Forecasting Models]
    E --> G[Annual Decline Warning Model]
    F --> H[Calibration and Prediction Intervals]
    G --> I[Risk Predictions]
    H --> J[FastAPI Inference Service]
    I --> J
    J --> K[Interactive Streamlit Dashboard]
    J --> L[Explainability and Drift Analysis]
```

## Dataset and Methodology

The project uses government-derived groundwater research data covering 2000–2024.

The data pipeline transforms approximately 1.12 million historical measurements into 2.6 million forecasting samples across multiple prediction horizons.

Key methodological principles include:

- Historical-only predictor construction.
- Seasonal observation alignment.
- Temporal training and evaluation separation.
- Comparison against baseline forecasting methods.
- Prediction interval calibration.
- Evaluation on a frozen 2022–2024 test period.

Generated forecasting samples are derived from historical measurements and should not be interpreted as additional independent observations.

Raw datasets are not redistributed in this repository.

For dataset attribution, acquisition instructions and preprocessing methodology, see:

- [`docs/dataset_card.md`](docs/dataset_card.md)
- [`docs/GW2_README.md`](docs/GW2_README.md)

## Getting Started

### Prerequisites

- Python 3.12 recommended.
- Git.
- Docker and Docker Compose (optional).

### 1. Clone the repository

```bash
git clone https://github.com/Pr3v3r/groundwater-intelligence-v2.git
cd groundwater-intelligence-v2
```

### 2. Install dependencies

```bash
cd deployment

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the API

```bash
uvicorn service:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

http://127.0.0.1:8000/docs

### 4. Launch the dashboard

Open another terminal, navigate to the `deployment` directory and activate the virtual environment.

```bash
source .venv/bin/activate
streamlit run dashboard.py
```

### 5. Run API tests

```bash
python -m pytest -q test_service.py
```

### Optional: Docker

Docker configuration is provided in the deployment directory.

```bash
docker compose up --build
```

Docker execution was not independently verified during repository consolidation.

## Repository Structure

```text
groundwater-intelligence-v2/
├── gw2/                  # Data preparation and feature engineering
├── scripts/              # Experimental and data-processing scripts
├── tests/                # Automated tests
├── outputs/
│   ├── gw3/              # Experimental results
│   ├── gw4/              # Model artifacts and evaluation evidence
│   └── GW6_temporal_results.json
├── deployment/           # Trained models, API, dashboard and serving tests
├── docs/                 # Methodology, dataset attribution and verification
├── requirements.txt      # Training dependencies
└── README.md
```

## Verification and Reproducibility

The repository preserves trained serving models, evaluation results, experimental artifacts, automated tests and methodological documentation.

During repository consolidation:

- Eight API tests were successfully rerun.
- All four serving model files matched the corresponding frozen GW4 model artifacts byte-for-byte.
- Final temporal evaluation results were preserved from the completed GW6 evaluation.

The full GW2 test suite timed out during consolidation. A network HTTP smoke test did not connect in that environment, and Docker and Streamlit execution could not be independently verified there.

The final temporal results were preserved rather than recomputed during packaging. Standalone reproduction scripts for the GW4 and GW6 stages are not included in the supplied artifacts.

See [`docs/GW6_5_VERIFICATION.md`](docs/GW6_5_VERIFICATION.md) for detailed verification records.

## Limitations

- This is a research prototype, not an official groundwater resource assessment system.
- Evaluation is based on historical data, not prospective field validation.
- Annual decline predictions are experimental and are not official CGWB risk categories.
- Model explanations describe predictive associations, not causal relationships.
- The early-warning model has a precision–recall trade-off and can produce false alarms.
- Final geographic generalization evaluation and MLflow integration were not completed.
- Rainfall integration was deferred due to data acquisition limitations.
- Public application hosting is not currently provided.

## Project Status

The portfolio implementation is complete, including the forecasting models, early-warning evaluation, inference API, interactive dashboard and supporting documentation.

The application is available for local execution. Public hosting is deferred.

## Author

**Pravar Singh**

B.Tech Computer Science and Engineering (AI & ML)  
Manipal Institute of Technology

- GitHub: https://github.com/Pr3v3r
- LinkedIn: https://linkedin.com/in/pravarsingh
- Portfolio: https://pravar.space
