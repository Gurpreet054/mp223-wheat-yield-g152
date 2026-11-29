# Group G152 — MP223: Wheat Yield per Acre (Guwahati)

[![MP223 CI](https://github.com/Gurpreet054/mp223-wheat-yield-g152/actions/workflows/ci.yml/badge.svg)](https://github.com/Gurpreet054/mp223-wheat-yield-g152/actions/workflows/ci.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.6-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-3.1.1-0194E2.svg?style=flat&logo=mlflow)](https://mlflow.org/)
[![DVC](https://img.shields.io/badge/DVC-3.58.0-945DD6.svg?style=flat&logo=dvc)](https://dvc.org/)
[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB.svg?style=flat&logo=python)](https://www.python.org/)

An end-to-end Machine Learning Operations (MLOps) pipeline for predicting wheat yield per acre (`yield_qtl_per_acre`) for the **Guwahati Kisan Producer Company**. The system encompasses automated data quality remediation, reproducible DVC tracking, MLflow experiment tracking & model registry, automated champion-challenger retraining, drift monitoring via Population Stability Index (PSI), and a containerized FastAPI microservice with Kubernetes deployment manifests.

---

## 1. Project Overview & Objectives

* **Course:** SCSE3040 MLOps | **Batch:** 63 | **Group:** G152 | **Problem ID:** MP223
* **Client:** Guwahati Kisan Producer Company
* **Core Objective:** Deliver reliable, real-time and batch wheat yield predictions per acre using agronomic, meteorological, and regional indicators.
* **Target Metric:** `yield_qtl_per_acre` (Wheat yield in quintals per acre)
* **Input Features:**
  * Numeric: `rainfall_mm`, `fertilizer_kg`, `sowing_delay_days`, `irrigation_count`, `soil_ph`, `farm_acres`
  * Categorical: `seed_variety`, `tehsil`

---

## 2. Team Members & Roles

| Enrolment No. | Name | Role | Primary Contributions & PRs |
| :--- | :--- | :--- | :--- |
| **S24CSEU2313** | **Gurpreet Nagar** | **Data Lead** | Data quality audit, 7 anomaly remediations (`data.py`), DVC data versioning, repo orchestration, PR #1 & PR #3 reviews |
| **S24CSEU2241** | **Ojas Vats** | **Model Lead** | Training pipeline (`train.py`), model evaluation, MLflow tracking & registry, batch scoring (`predict.py`), PR #1 (`model-lead-ojas`) |
| **S24CSEU2199** | **Pratham Raj** | **Service Lead** | FastAPI service (`app/main.py`), Pydantic input/output schemas, test suite (`tests/test_api.py`), Dockerfile, PR #2 (`feature/service-lead-api`) |
| **S24CSEU2594** | **Rhea Mathur** | **Ops Lead** | Structured JSON logging (`logging_config.py`), drift monitoring (`monitor.py`), champion v2 retraining (`retrain.py`), CI (`ci.yml`), K8s manifests, PR #3 (`feature/ops-infrastructure`) |

---

## 3. Project Architecture & Workflow

```mermaid
flowchart TD
    subgraph Data_Layer ["Data Management & Quality"]
        D1["Raw Datasets<br/>(train.csv, later.csv)"] --> D2["DVC Tracking<br/>(.dvc files)"]
        D1 --> D3["Data Quality Audit<br/>(7 Anomalies Cleaned in data.py)"]
        D3 --> D4["Cleaned Datasets<br/>(Remediated Unit Mixups, Outliers, Sentinels)"]
    end

    subgraph Modeling_Layer ["Model Training & Registry"]
        D4 --> M1["Pipeline (ColumnTransformer + Regressor)"]
        M1 --> M2["Experiment Tracking & Runs<br/>(mlflow.db / mlruns)"]
        M2 --> M3["Champion Model Selection<br/>(LinearRegression v3)"]
        M3 --> M4["Serialized Champion<br/>(models/model.joblib)"]
    end

    subgraph Serving_Layer ["Inference & API Microservice"]
        M4 --> S1["FastAPI Application<br/>(app/main.py)"]
        S1 --> S2["Endpoints: GET /health, POST /predict"]
        S1 --> S3["Structured JSON Logging<br/>(logging_config.py)"]
        M4 --> S4["Batch Holdout Scoring<br/>(src/mp223/predict.py)"]
    end

    subgraph Ops_Layer ["MLOps, Monitoring & Deployment"]
        D1 --> O1["PSI Drift Detection & Group MAE<br/>(src/mp223/monitor.py)"]
        O1 --> O2["Drift & Findings Report<br/>(reports/findings.yaml)"]
        O2 --> O3["Automated Retraining & Promotion<br/>(src/mp223/retrain.py)"]
        O3 -->|5% MAE Improvement Gate| M4
        S1 --> O4["Containerization (Dockerfile)"]
        O4 --> O5["Kubernetes Orchestration<br/>(k8s/deployment.yaml, k8s/service.yaml)"]
        S1 --> O6["Automated CI Pipeline<br/>(GitHub Actions ci.yml)"]
    end
```

---

## 4. Technologies & Tools

* **Programming Language:** Python `3.12` (Container / CI standard) / Python `3.13` (Local verified)
* **API Framework:** FastAPI `0.115.6`, Uvicorn `0.34.0`, Pydantic `2.10.4`
* **Machine Learning:** Scikit-Learn `1.5.2`, NumPy `2.1.3`, Pandas `2.2.3`, Joblib `1.4.2`
* **Experiment Tracking & Registry:** MLflow `3.1.1` (SQLite store `sqlite:///mlflow.db`), SQLAlchemy `2.0.36`
* **Data Versioning & Config:** DVC `3.58.0`, PyYAML `6.0.2`, Pathspec `0.12.1`
* **Automated Testing:** Pytest `8.3.4`, HTTPX `0.28.1`
* **DevOps & Containers:** Docker, Kubernetes (apps/v1 Deployment, v1 ClusterIP Service)
* **CI/CD:** GitHub Actions (`.github/workflows/ci.yml`)

---

## 5. Repository Structure

```text
mp223-wheat-yield-g152/
├── .dvc/                           # DVC configuration directory
│   ├── .gitignore
│   └── config                      # DVC config (local project tracking)
├── .github/
│   └── workflows/
│       └── ci.yml                  # GitHub Actions CI workflow (Python 3.12 + Pytest)
├── app/
│   ├── __init__.py
│   └── main.py                     # FastAPI REST service & schema validation
├── data/
│   └── raw/
│       ├── .gitignore
│       ├── holdout_features.csv    # 250 unlabelled evaluation rows (Present)
│       ├── train.csv.dvc           # DVC pointer for original training set
│       └── later.csv.dvc           # DVC pointer for production/monitoring set
├── k8s/
│   ├── deployment.yaml             # Kubernetes 3-replica Deployment with probes
│   └── service.yaml                # Kubernetes ClusterIP Service spec
├── mlruns/                         # MLflow file store with run metadata & artifacts
├── models/
│   └── model.joblib                # Champion trained model artifact (Present)
├── predictions/
│   └── holdout_predictions.csv     # Scored batch predictions on holdout set
├── reports/
│   └── findings.yaml               # Audit results: anomalies, drift metrics, retraining
├── src/
│   └── mp223/
│       ├── __init__.py
│       ├── data.py                 # Data audit & 7-point remediation pipeline
│       ├── logging_config.py       # JSONFormatter for stdout structured logs
│       ├── monitor.py              # PSI calculation & tehsil group-wise MAE
│       ├── predict.py              # Batch scoring script for holdout features
│       ├── retrain.py              # Champion-vs-challenger retraining pipeline
│       └── train.py                # Initial training, MLflow logging & registry
├── tests/
│   ├── __init__.py
│   └── test_api.py                 # Pytest test suite (6/6 passing tests)
├── .dockerignore                   # Docker build context exclusions
├── .dvcignore                      # DVC tracking exclusions
├── .gitattributes                  # LF/CRLF normalization
├── .gitignore                      # Git ignored files & models/data rules
├── Dockerfile                      # Container image definition
├── mlflow.db                       # SQLite database for MLflow experiments (Present)
├── params.yaml                     # Pipeline parameters & paths
├── README.md                       # Comprehensive project documentation
└── requirements.txt                # Pinned dependency specifications
```

---

## 6. System Prerequisites & Environment Setup

### Prerequisites
* **Operating System:** Windows 10/11, macOS, or Linux
* **Python:** Python `3.12.x` (recommended) or Python `3.13.x`
* **Git:** Installed and available on your PATH

### 1. Create Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

**Windows (Git Bash):**
```bash
source .venv/Scripts/activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 2. Install Pinned Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify dependency integrity:
```bash
pip check
```
*(Expected output: `No broken requirements found.`)*

---

## 7. Component Verification Status

| Component | Status | Verification Details |
| :--- | :---: | :--- |
| **Git Branches & Commits** | **VERIFIED** | All 4 team members' PRs merged into `main` (`6b22046`, `ec63ef5`, `51854cc`). |
| **Dependencies (`requirements.txt`)** | **VERIFIED** | 14/14 packages resolve cleanly on Windows with binary wheels. |
| **Unit & API Tests (`pytest`)** | **VERIFIED** | 6/6 tests passing (`tests/test_api.py`) covering status, predictions & validations. |
| **FastAPI Service (`app/main.py`)** | **VERIFIED** | Starts on port `8000`. GET `/health` (200), POST `/predict` (200), Swagger docs active. |
| **Batch Scoring (`src/mp223/predict.py`)** | **VERIFIED** | Successfully generates 250 predictions from `data/raw/holdout_features.csv`. |
| **MLflow Local Registry (`mlflow.db`)** | **VERIFIED** | SQLite backend has 3 active experiments, 7 runs, and registered model champion v3. |
| **DVC Remote Cloud Retrieval** | **VERIFIED** | DagsHub remote configured (`origin`). `dvc pull` verified on fresh clone fetching both datasets (`train.csv` and `later.csv`). |
| **Model Training (`src/mp223/train.py`)** | **PARTIALLY VERIFIED** | Data preprocessing and pipeline code reviewed; separate in-memory model evaluation achieved R² = 0.9528. Full end-to-end execution of `train.py` has not been confirmed. |
| **Drift Monitoring (`src/mp223/monitor.py`)** | **PARTIALLY VERIFIED** | 10-bin PSI calculations verified against `findings.yaml`. Dynamic tehsil-wise MAE calculation and worst-group identification are currently omitted from the script. |
| **Retraining Pipeline (`src/mp223/retrain.py`)**| **PARTIALLY VERIFIED** | 70/30 split and 5% MAE champion promotion logic verified in-memory. Retraining MLflow run currently omits logging original `train.csv` `data_sha256`. |
| **Docker Containerization** | **CONFIGURED** | Dockerfile valid; not run locally as Docker Desktop daemon was stopped. |
| **Kubernetes Manifests** | **CONFIGURED** | `deployment.yaml` and `service.yaml` valid; no active local cluster. |

---

## 8. Data Management & DVC Instructions

### Verified DVC Remote (DagsHub)
* **DVC Remote Endpoint:** `https://dagshub.com/Gurpreet054/mp223-wheat-yield-g152.dvc`
* **Tracked Datasets & Verified Hashes:**
  * `data/raw/train.csv`: Size: 75,814 bytes, 1,000 rows × 12 columns, MD5: `f31158bbc5bf579b322ef416756b9fb7`
  * `data/raw/later.csv`: Size: 22,751 bytes, 300 rows × 12 columns, MD5: `0e6286971b70d94c3c3d2c3f3fd4e6c8`
  * `data/raw/holdout_features.csv`: Size: 16,018 bytes, 250 rows × 10 columns (Committed directly in Git)

### Fresh Clone DVC Retrieval Instructions
To pull datasets from the DagsHub remote in a fresh clone:
1. Configure your DagsHub authentication locally (credentials are stored strictly in `.dvc/config.local` and ignored by Git):
   ```bash
   dvc remote modify --local origin auth basic
   dvc remote modify --local origin user <dagshub-username>
   dvc remote modify --local origin password <dagshub-token>
   ```
2. Pull the datasets:
   ```bash
   dvc pull
   ```
   *(Verified output: `2 files added and 2 files fetched`)*

### Dataset Protection Rules
1. **DO NOT** edit or open raw CSV files in Microsoft Excel (to avoid date/encoding corruption).
2. **DO NOT** force-add or commit raw CSV files to Git (`.gitignore` protects `data/raw/*.csv`).

### Data Quality & Remediation Logic (`src/mp223/data.py`)
The pipeline automatically identifies and resolves 7 anomalies:
1. **Target Leakage:** Drops `yield_from_mandi_receipt` from training features.
2. **Unit Mixup:** Divides `fertilizer_kg` by 1000 for `Tehsil West` where values were entered in grams (> 500).
3. **Sentinel Values:** Replaces `-999` in `soil_ph` with median valid pH.
4. **Duplicates:** Deduplicates identical rows.
5. **Sensor Glitches:** Audits stuck runs in `irrigation_count`.
6. **Data Entry Typos:** Corrects 10x multiplier typos on `yield_qtl_per_acre > 50` by dividing by 10.
7. **Categorical Consistency:** Aligns category levels across splits.

---

## 9. FastAPI Prediction Service

### 1. Launch the Application

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH="src;."
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Git Bash / Linux / macOS:**
```bash
export PYTHONPATH="src:."
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Interactive API Documentation
* **Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* **ReDoc UI:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### 3. API Endpoints

#### `GET /health`
Verifies service availability for load balancers and Kubernetes probes.
* **Response (HTTP 200):**
  ```json
  {"status": "ok"}
  ```

#### `POST /predict`
Generates wheat yield prediction per acre.
* **Sample Request (cURL):**
  ```bash
  curl -X POST "http://127.0.0.1:8000/predict" \
       -H "Content-Type: application/json" \
       -d '{
         "rainfall_mm": 795.0,
         "fertilizer_kg": 120.8,
         "sowing_delay_days": 14,
         "irrigation_count": 4,
         "soil_ph": 7.6,
         "farm_acres": 8.66,
         "seed_variety": "HD-2967",
         "tehsil": "Tehsil West"
       }'
  ```
* **Sample Response (HTTP 200):**
  ```json
  {
    "yield_qtl_per_acre": 27.8818,
    "prediction": 27.8818
  }
  ```
* **Validation Guards:**
  * `rainfall_mm`: Must be $\le 2000$ (HTTP 422 if exceeded).
  * `farm_acres`: Must be $\ge 0$ (HTTP 422 if negative).
  * Missing required fields return HTTP 422.

---

## 10. Batch Prediction Pipeline

Scoring the unlabelled holdout features dataset (`data/raw/holdout_features.csv`) with the champion model:

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH="src;."
python src/mp223/predict.py
```

**Git Bash / Linux:**
```bash
export PYTHONPATH="src:."
python src/mp223/predict.py
```

* **Input:** `data/raw/holdout_features.csv` (250 records)
* **Output:** `predictions/holdout_predictions.csv` (250 records with columns `record_id,prediction`)

---

## 11. Model Training Pipeline (`src/mp223/train.py`)

*(Requires placing `data/raw/train.csv`)*

The training script performs chronological 80/20 train/validation splitting, builds Scikit-learn pipelines with `ColumnTransformer` (median numeric imputation + standard scaling; most frequent categorical imputation + OneHotEncoding), evaluates `LinearRegression`, `RandomForestRegressor`, and `GradientBoostingRegressor`, logs all metrics/models to MLflow, and registers the top model with the `@champion` alias.

**Execution Command:**
```powershell
# PowerShell
$env:PYTHONPATH="src;."
python src/mp223/train.py
```
```bash
# Git Bash
export PYTHONPATH="src:."
python src/mp223/train.py
```

---

## 12. Monitoring & Drift Pipeline (`src/mp223/monitor.py`)

*(Requires `data/raw/train.csv` and `data/raw/later.csv`)*

Computes Population Stability Index (PSI) across 10 equal-width reference bins with Laplace smoothing for numerical features to detect data drift between baseline training and incoming production observations.

**Execution Command:**
```powershell
# PowerShell
$env:PYTHONPATH="src;."
python src/mp223/monitor.py
```
```bash
# Git Bash
export PYTHONPATH="src:."
python src/mp223/monitor.py
```

* **Outputs:** Displays drift per feature to stdout and writes results directly to `reports/findings.yaml`.
* **Findings Summary:** `rainfall_mm` exhibited significant drift ($\text{PSI} \approx 5.39$).
* **Implementation Note:** PSI drift calculation across numerical features is fully implemented. However, dynamic group-wise MAE calculation by tehsil and identification of the worst-served group are not yet implemented in `src/mp223/monitor.py` (reference metrics in `reports/findings.yaml` were pre-computed).

---

## 13. Retraining Pipeline (`src/mp223/retrain.py`)

*(Requires `data/raw/train.csv` and `data/raw/later.csv`)*

Implements an automated champion-challenger gate:
1. Splits `later.csv` chronologically: first 70% added to training pool, final 30% reserved for holdout comparison.
2. Evaluates the incumbent champion (v1) on the 30% evaluation window.
3. Fits challenger model (v2) on combined data.
4. **Promotion Gate:** Promotes v2 to champion and updates `models/model.joblib` only if Mean Absolute Error (MAE) improves by at least **5.0%**.
5. Logs experiment to MLflow under `mp223-wheat-yield-retraining`.
* **MLflow Tracking Note:** The retraining script logs training strategy, row counts, and evaluation metrics. However, the current retraining MLflow run does not log the original `train.csv` `data_sha256` parameter (which is logged in `train.py`).

**Execution Command:**
```powershell
# PowerShell
$env:PYTHONPATH="src;."
python src/mp223/retrain.py
```
```bash
# Git Bash
export PYTHONPATH="src:."
python src/mp223/retrain.py
```

---

## 14. MLflow Experiment Tracking & Registry

The project uses a local SQLite database backend (`mlflow.db`) for tracking runs and model registry entries.

### Launch MLflow UI
```powershell
# PowerShell / Git Bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

* **Tracking Database:** `mlflow.db` (Local SQLite store)
* **Artifact Directory:** `mlruns/`
* **Tracked Experiments:**
  * `mp223-wheat-yield` (Initial training runs)
  * `mp223-wheat-yield-retraining` (Retraining candidate evaluations)
* **Registered Model:** `mp223-wheat-yield-model` (Alias `@champion` points to Version 3)
* **Artifact Portability Note:** The serialized champion pipeline is committed directly at `models/model.joblib`. However, inside `mlflow.db`, the raw artifact URI for champion Version 3 points to a machine-specific local path (`file:///Users/rheamathur/.../mlruns-local`). While the SQLite database metadata and the standalone `model.joblib` artifact are present in the repository, the raw MLflow candidate artifact directory for Version 3 is machine-specific rather than universally portable across clones.

---

## 15. Automated Testing Suite

The project includes unit, validation, and endpoint tests in `tests/test_api.py`.

Run the test suite with verbose output:
```powershell
# PowerShell
$env:PYTHONPATH="src;."
pytest -v
```
```bash
# Git Bash
export PYTHONPATH="src:."
pytest -v
```

### Verified Test Cases (6/6 Passing):
1. `test_health_endpoint`: Asserts GET `/health` returns HTTP 200 and `{"status": "ok"}`.
2. `test_predict_valid_sample`: Asserts POST `/predict` returns HTTP 200 with valid yield prediction.
3. `test_predict_invalid_rainfall_exceeds_maximum`: Asserts `rainfall_mm > 2000` is rejected with HTTP 422.
4. `test_predict_invalid_farm_acres_negative`: Asserts `farm_acres < 0` is rejected with HTTP 422.
5. `test_predict_boundary_conditions`: Tests edge limits (`rainfall_mm=2000.0`, `farm_acres=0.0`).
6. `test_predict_missing_required_fields`: Asserts payload with omitted features returns HTTP 422.

---

## 16. Containerization (Docker)

The application is containerized using `Dockerfile` with multi-layer caching and non-root unbuffered execution.

### Build Container Image
```bash
docker build -t mp223-api:1.0 .
```

### Run Container Locally
```bash
docker run -d --name mp223-service -p 8000:8000 mp223-api:1.0
```

Verify running container:
```bash
curl http://127.0.0.1:8000/health
```

---

## 17. Kubernetes Orchestration

Deployment manifests are provided in `k8s/`:

### Manifest Details:
* **`k8s/deployment.yaml`**: 3 replicas of `mp223-api:1.0`, configured with HTTP `/health` liveness (15s delay) and readiness (5s delay) probes.
* **`k8s/service.yaml`**: Exposes the service internally via a `ClusterIP` on port 80 routing to container port 8000.

### Deployment Commands:
```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

Check rollout status:
```bash
kubectl get deployments
kubectl get pods -l app=mp223-api
kubectl get svc mp223-svc
```

---

## 18. Continuous Integration (CI)

The GitHub Actions CI pipeline is configured in `.github/workflows/ci.yml`. On every push to the repository:
1. Checks out the code.
2. Sets up Python `3.12`.
3. Upgrades pip and installs `requirements.txt`.
4. Executes the full test suite with `pytest -v`.

---

## 19. Troubleshooting & FAQ

### Issue: `ModuleNotFoundError: No module named 'src'` or `'mp223'`
* **Cause:** The project root or `src/` directory is not on Python's module search path.
* **Fix (PowerShell):** `$env:PYTHONPATH="src;."`
* **Fix (Git Bash / Linux):** `export PYTHONPATH="src:."`

### Issue: `FileNotFoundError: data/raw/train.csv` when running training or monitoring
* **Cause:** Raw datasets are managed via DVC and excluded from Git tracking.
* **Fix:** Retrieve the datasets directly from the configured DagsHub DVC remote using `dvc pull` (ensure local credentials are set in `.dvc/config.local`). Alternatively, copy original dataset files directly into `data/raw/`.

### Issue: `dvc pull` returns `401 Unauthorized` or missing cache files
* **Cause:** DVC remote authentication is missing or expired in your local environment.
* **Fix:** Configure your local DagsHub credentials (stored safely in `.dvc/config.local` and ignored by Git):
  ```bash
  dvc remote modify --local origin auth basic
  dvc remote modify --local origin user <dagshub-username>
  dvc remote modify --local origin password <dagshub-token>
  dvc pull
  ```

### Issue: `failed to connect to the docker API at npipe`
* **Cause:** Docker Desktop is installed but the background engine is stopped.
* **Fix:** Open Docker Desktop on Windows 11 and ensure the Docker engine is running before executing `docker` or `kubectl` commands.

---

## 20. Known Limitations

1. **DVC Cloud Remote Authentication:** DVC remote storage is configured on DagsHub (`https://dagshub.com/Gurpreet054/mp223-wheat-yield-g152.dvc`). Remote download via `dvc pull` requires local HTTP Basic authentication via personal access token (`.dvc/config.local`).
2. **Raw Training Data Git Exclusion:** Per MLOps best practices, raw datasets (`train.csv` and `later.csv`) are excluded from Git tracking and managed strictly via DVC pointers.
3. **Local Docker / Kubernetes:** Docker and Kubernetes manifests are fully structured and verified syntactically, but execution requires starting Docker Desktop on the host machine.
4. **Python Version Convergence:** Docker and GitHub Actions CI use Python `3.12`. Local development has been verified on Python `3.13` with binary wheels.
5. **MLflow Candidate Artifact Portability:** The candidate model Version 3 raw artifact URI in `mlflow.db` points to a machine-specific local path (`file:///Users/rheamathur/...`). The standalone champion model artifact is committed at `models/model.joblib`.
6. **Dynamic Group MAE in Monitoring:** `src/mp223/monitor.py` implements PSI drift calculation; dynamic tehsil-wise MAE calculation and worst-served group identification are not yet automated in the script.
