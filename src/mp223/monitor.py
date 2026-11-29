from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mp223.data import clean_train_data


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data/raw/train.csv"
LATER_PATH = ROOT / "data/raw/later.csv"
FINDINGS_PATH = ROOT / "reports/findings.yaml"

FEATURES = [
    "rainfall_mm",
    "fertilizer_kg",
    "sowing_delay_days",
    "irrigation_count",
    "soil_ph",
    "farm_acres",
]

N_BINS = 10
EPSILON = 1e-6


def calculate_psi(reference, current, n_bins=N_BINS):
    """
    Calculate PSI using equal-width bins derived from reference data.
    Values outside the reference range are assigned to edge bins.
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Reference and current data must contain valid values.")

    minimum = reference.min()
    maximum = reference.max()

    if minimum == maximum:
        raise ValueError(
            "Cannot create equal-width bins for a constant reference feature."
        )

    edges = np.linspace(minimum, maximum, n_bins + 1)

    # Clamp out-of-range values into the first/last reference bins.
    reference = np.clip(reference, minimum, maximum)
    current = np.clip(current, minimum, maximum)

    reference_counts, _ = np.histogram(reference, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)

    reference_pct = reference_counts / len(reference)
    current_pct = current_counts / len(current)

    # Smoothing prevents log(0) when a bin has no observations.
    reference_pct = reference_pct + EPSILON
    current_pct = current_pct + EPSILON

    # Normalize after smoothing.
    reference_pct = reference_pct / reference_pct.sum()
    current_pct = current_pct / current_pct.sum()

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


def main():
    print("Loading datasets...")

    train_raw = pd.read_csv(TRAIN_PATH)
    later = pd.read_csv(LATER_PATH)

    print("Cleaning training reference data...")
    train = clean_train_data(train_raw)

    results = {}

    print("\nCalculating PSI using 10 equal-width bins:\n")

    for feature in FEATURES:
        psi = calculate_psi(
            train[feature],
            later[feature],
        )

        results[feature] = round(psi, 6)
        print(f"{feature:22s} PSI = {psi:.6f}")

    most_drifted = max(results, key=results.get)

    print(f"\nMost drifted feature: {most_drifted}")
    print(f"Highest PSI: {results[most_drifted]:.6f}")

    # Update only the monitoring PSI fields.
    with open(FINDINGS_PATH, "r") as file:
        findings = yaml.safe_load(file) or {}

    monitoring = findings.setdefault("monitoring", {})
    monitoring["psi"] = results
    monitoring["most_drifted_feature"] = most_drifted

    with open(FINDINGS_PATH, "w") as file:
        yaml.safe_dump(
            findings,
            file,
            sort_keys=False,
            default_flow_style=False,
        )

    print(f"\nUpdated: {FINDINGS_PATH}")


if __name__ == "__main__":
    main()
