from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error

from cinema_occupancy.cleaning import clean_data


NUMERIC_FEATURES = [
    "ticket_price_rs",
    "days_since_release",
    "star_rating",
    "show_hour",
    "screen_seats",
    "distance_to_metro_km",
]

LOCATION_GROUPS = ["City Centre", "Mall", "Highway"]


def calculate_psi(reference, comparison, bins=10):
    """Calculate Population Stability Index using reference-data quantiles."""
    reference = pd.Series(reference).dropna().astype(float)
    comparison = pd.Series(comparison).dropna().astype(float)

    if reference.empty or comparison.empty:
        raise ValueError("PSI requires non-empty reference and comparison data.")

    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    reference_bins = pd.cut(reference, bins=edges, include_lowest=True)
    comparison_bins = pd.cut(comparison, bins=edges, include_lowest=True)

    categories = reference_bins.cat.categories

    expected = (
        reference_bins.value_counts(sort=False)
        .reindex(categories, fill_value=0)
        .to_numpy(dtype=float)
    )
    actual = (
        comparison_bins.value_counts(sort=False)
        .reindex(categories, fill_value=0)
        .to_numpy(dtype=float)
    )

    epsilon = 1e-6
    expected_pct = (expected + epsilon) / (expected.sum() + epsilon * len(expected))
    actual_pct = (actual + epsilon) / (actual.sum() + epsilon * len(actual))

    return float(
        np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    )


def calculate_monitoring(train_df, later_df, model):
    """Calculate feature drift and champion-model MAE by location."""
    train_clean = clean_data(train_df)
    later_clean = clean_data(later_df)

    psi = {
        feature: round(
            calculate_psi(train_clean[feature], later_clean[feature]), 6
        )
        for feature in NUMERIC_FEATURES
    }

    # Match retrain.py: evaluate on the final 30% of later.csv by date.
    later_ordered = later_clean.copy()
    later_ordered["date"] = pd.to_datetime(later_ordered["date"])
    later_ordered = later_ordered.sort_values(
        "date", kind="stable"
    ).reset_index(drop=True)

    split = int(len(later_ordered) * 0.7)
    check_data = later_ordered.iloc[split:].copy()

    features = list(model.feature_names_in_)
    missing = [column for column in features if column not in check_data.columns]
    if missing:
        raise ValueError(f"Missing model input features: {missing}")

    predictions = model.predict(check_data[features])
    errors = pd.DataFrame({
        "location": check_data["location"].to_numpy(),
        "actual": check_data["occupancy_pct"].to_numpy(),
        "predicted": predictions,
    })

    mae_by_group = {}
    for group in LOCATION_GROUPS:
        group_data = errors[errors["location"] == group]
        if group_data.empty:
            raise ValueError(f"No evaluation records found for location: {group}")

        mae_by_group[group] = round(
            mean_absolute_error(group_data["actual"], group_data["predicted"]),
            4,
        )

    return {
        "psi": psi,
        "most_drifted_feature": max(psi, key=psi.get),
        "mae_by_group": mae_by_group,
        "worst_served_group": max(mae_by_group, key=mae_by_group.get),
    }


def main():
    config = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))

    train_path = Path(config["data"]["train_path"])
    later_path = Path(config["data"]["later_path"])

    train_df = pd.read_csv(train_path)
    later_df = pd.read_csv(later_path)
    model = joblib.load("models/model.joblib")

    results = calculate_monitoring(train_df, later_df, model)

    findings_path = Path("reports/findings.yaml")
    findings = yaml.safe_load(findings_path.read_text(encoding="utf-8"))
    findings["monitoring"].update(results)

    findings_path.write_text(
        yaml.safe_dump(findings, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    print("Monitoring results:")
    print(yaml.safe_dump(results, sort_keys=False))


if __name__ == "__main__":
    main()

