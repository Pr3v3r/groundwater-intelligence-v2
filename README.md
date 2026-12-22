# Groundwater Intelligence 2.0

Seasonal groundwater-depth forecasting and experimental annual decline warnings for India.
Uses government-derived research data (2000–2024), historical-only features and LightGBM.
This is a research prototype, not an official groundwater resource assessment.

## Results

Frozen temporal evaluation (2022–2024), 156,108 horizon-specific examples:

| Horizon | Baseline MAE (m) | Model MAE (m) | Reduction |
|---|---:|---:|---:|
| Next season | 2.234 | 1.609 | 28.0% |
| Two seasons | 2.132 | 1.823 | 14.5% |
| Same season next year | 2.134 | 1.956 | 8.4% |

Annual warning: AP 0.5335, ROC-AUC 0.7049, recall 63.86%, precision 46.93%.
Detected 7,572 of 11,857 observed annual declines of at least one metre.
Nominal 90% intervals achieved 89.94–91.05% empirical coverage.
See `outputs/GW6_temporal_results.json` for full metrics including RMSE and R².

## Run the prototype

Python 3.12 recommended. From the repository root:

```bash
cd deployment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q test_service.py
uvicorn service:app --host 127.0.0.1 --port 8000
```

In another terminal, activate the same environment and run `streamlit run dashboard.py`
from `deployment/`. API docs: http://127.0.0.1:8000/docs.
Alternatively, from `deployment/`, run `docker compose up --build`.

## Architecture

```mermaid
flowchart TD
 A[Research dataset] --> B[Identity resolution and seasonal observations]
 B --> C[Historical features and locked splits]
 C --> D[Forecast and decline models]
 D --> E[Calibration and residual intervals]
 E --> F[FastAPI inference]
 F --> G[Streamlit dashboard]
 F --> H[Descriptive drift checks]
```

## Repository map

- `gw2/`, `tests/`, `scripts/`: data foundation and GW3 experimental scripts.
- `outputs/gw3/`, `outputs/gw4/`: model experiments and saved evidence.
- `deployment/`: frozen models, API, UI, tests and Docker configuration.
- `docs/`: methodology, dataset attribution and closure verification.
- `outputs/GW6_temporal_results.json`: preserved final temporal metrics.

Raw datasets are not distributed. See `docs/dataset_card.md` and `docs/GW2_README.md`
for acquisition and original data pipeline instructions. Training dependencies are in
`requirements.txt`; serving dependencies are separate.

## Verification and limitations

Eight API tests were rerun successfully during consolidation; all four serving model
files match GW4 byte-for-byte. Full GW2 test reruns timed out during consolidation.
A network HTTP smoke test did not connect; Docker and Streamlit are unavailable in
the verification environment. No public deployment is claimed. GW4 and GW6 standalone
reproduction scripts are not included in the supplied artifacts. Final geographic
test evaluation and MLflow integration are unfinished. Rainfall integration was
deferred because acquisition failed. Final temporal metrics are preserved from GW6,
not recomputed during packaging. Predictions are experimental, not causal explanations
or official CGWB categories. See `docs/GW6_5_VERIFICATION.md`.
