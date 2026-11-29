from pathlib import Path
import shutil

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from mlflow import MlflowClient
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from mp223.data import clean_train_data
from mp223.train import FEATURES, TARGET, MODEL, ROOT


V1_ARTIFACT = (
    ROOT / "mlruns/1/models/"
    "m-69f2c0efe85e40bfb89f4efd2fb70b36/artifacts"
)

TRAIN_PATH = ROOT / "data/raw/train.csv"
LATER_PATH = ROOT / "data/raw/later.csv"
FINDINGS_PATH = ROOT / "reports/findings.yaml"
MODEL_OUTPUT = ROOT / "models/model.joblib"

EXPERIMENT_NAME = "mp223-wheat-yield-retraining"
IMPROVEMENT_THRESHOLD = 0.05


def main():
    # Configure MLflow to use the portable retraining experiment.
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    client = MlflowClient()

    # 1. Load the original v1 model.
    if not V1_ARTIFACT.exists():
        raise FileNotFoundError(f"Original v1 artifact not found: {V1_ARTIFACT}")

    v1 = mlflow.sklearn.load_model(str(V1_ARTIFACT))

    # 2. Load and clean original training data.
    train_raw = pd.read_csv(TRAIN_PATH)
    train = clean_train_data(train_raw)

    # 3. Sort later data chronologically and split 70/30.
    later = pd.read_csv(LATER_PATH)
    later["date"] = pd.to_datetime(later["date"])
    later = later.sort_values("date").reset_index(drop=True)

    split_index = int(len(later) * 0.70)

    later_train = clean_train_data(
        later.iloc[:split_index].copy()
    )
    later_check = clean_train_data(
        later.iloc[split_index:].copy()
    )

    # 4. Evaluate v1 on the final 30%.
    v1_predictions = v1.predict(later_check[FEATURES])
    mae_v1 = mean_absolute_error(
        later_check[TARGET],
        v1_predictions,
    )

    # 5. Build v2 training data.
    combined = pd.concat(
        [train, later_train],
        ignore_index=True,
    )

    # Use the same preprocessing and estimator architecture as v1.
    v2 = clone(v1)
    v2.fit(combined[FEATURES], combined[TARGET])

    # 6. Evaluate v2 on exactly the same final 30%.
    v2_predictions = v2.predict(later_check[FEATURES])
    mae_v2 = mean_absolute_error(
        later_check[TARGET],
        v2_predictions,
    )

    threshold = mae_v1 * (1 - IMPROVEMENT_THRESHOLD)
    promote = mae_v2 <= threshold

    print("\nRETRAINING COMPARISON")
    print("---------------------")
    print(f"Original training rows: {len(train)}")
    print(f"Later training rows: {len(later_train)}")
    print(f"Combined v2 training rows: {len(combined)}")
    print(f"Evaluation rows: {len(later_check)}")
    print(f"Evaluation dates: {later_check['date'].min()} to {later_check['date'].max()}")
    print(f"V1 MAE: {mae_v1:.6f}")
    print(f"V2 MAE: {mae_v2:.6f}")
    print(f"Required maximum V2 MAE: {threshold:.6f}")
    print(f"Improvement: {(mae_v1 - mae_v2) / mae_v1 * 100:.2f}%")
    print("Decision:", "PROMOTE" if promote else "KEEP V1")

    # 7. Log v2 and its evaluation in the portable experiment.
    with mlflow.start_run(run_name="linear_regression_v2") as run:
        mlflow.log_params({
            "model_type": "linear_regression",
            "training_strategy": "clean_train_plus_first_70_percent_later",
            "original_training_rows": len(train),
            "later_training_rows": len(later_train),
            "evaluation_rows": len(later_check),
            "evaluation_start": str(later_check["date"].min()),
            "evaluation_end": str(later_check["date"].max()),
            "improvement_threshold": IMPROVEMENT_THRESHOLD,
        })

        mlflow.log_metrics({
            "mae_v1_on_check": float(mae_v1),
            "mae_v2_on_check": float(mae_v2),
            "required_max_v2_mae": float(threshold),
            "improvement_percent": float(
                (mae_v1 - mae_v2) / mae_v1 * 100
            ),
        })

        model_info = mlflow.sklearn.log_model(
            v2,
            name="model",
            input_example=combined[FEATURES].head(3),
        )

        run_id = run.info.run_id

    # 8. Register the candidate. Do not change champion unless it qualifies.
    registered = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=MODEL,
    )

    print(f"\nRegistered candidate version: {registered.version}")
    print(f"Candidate run ID: {run_id}")

    # 9. Update champion only when the 5% improvement condition is met.
    if promote:
        client.set_registered_model_alias(
            MODEL,
            "champion",
            registered.version,
        )

        # The FastAPI service loads this joblib artifact.
        MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(v2, MODEL_OUTPUT)

        champion_version = registered.version
        decision = "promote"
        best_run_id = run_id
    else:
        champion = client.get_model_version_by_alias(MODEL, "champion")
        champion_version = champion.version
        decision = "keep_v1"
        best_run_id = None

    # 10. Update findings without discarding existing report fields.
    with open(FINDINGS_PATH, "r") as file:
        findings = yaml.safe_load(file) or {}

    tracking = findings.setdefault("tracking", {})
    monitoring = findings.setdefault("monitoring", {})

    if promote:
        tracking["best_run_id"] = best_run_id
        tracking["champion_version"] = int(champion_version)

    monitoring["mae_v1_on_check"] = round(float(mae_v1), 6)
    monitoring["mae_v2_on_check"] = round(float(mae_v2), 6)
    monitoring["decision"] = decision
    monitoring["retraining"] = {
        "candidate_version": int(registered.version),
        "candidate_run_id": run_id,
        "evaluation_rows": int(len(later_check)),
        "improvement_percent": round(
            float((mae_v1 - mae_v2) / mae_v1 * 100), 4
        ),
        "required_improvement_percent": 5.0,
    }

    with open(FINDINGS_PATH, "w") as file:
        yaml.safe_dump(
            findings,
            file,
            sort_keys=False,
            default_flow_style=False,
        )

    print("\nFINAL RESULT")
    print("------------")
    print("Decision:", decision)
    print("Champion version:", champion_version)
    print("Updated findings:", FINDINGS_PATH)


if __name__ == "__main__":
    main()
