import joblib
import pandas as pd

from mp223.train import ROOT, FEATURES


def main():
    model = joblib.load(ROOT / "models/model.joblib")

    holdout = pd.read_csv(
        ROOT / "data/raw/holdout_features.csv"
    )

    predictions = model.predict(holdout[FEATURES])

    result = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": predictions,
    })

    output = ROOT / "predictions/holdout_predictions.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)

    print(f"Saved {len(result)} predictions to {output}")


if __name__ == "__main__":
    main()
