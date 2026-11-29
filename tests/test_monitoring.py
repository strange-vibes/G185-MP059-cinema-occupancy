import numpy as np
import pandas as pd
import pytest

from cinema_occupancy.monitoring import (
    NUMERIC_FEATURES,
    calculate_monitoring,
    calculate_psi,
)


def test_psi_is_zero_for_identical_distributions():
    values = pd.Series(range(100))
    assert calculate_psi(values, values) == pytest.approx(0.0)


def test_psi_detects_distribution_shift():
    reference = pd.Series(np.arange(100))
    comparison = pd.Series(np.arange(100) + 50)

    assert calculate_psi(reference, comparison) > 0


def test_psi_rejects_empty_data():
    with pytest.raises(ValueError):
        calculate_psi([], [1, 2, 3])


def test_monitoring_calculates_location_mae():
    class DummyModel:
        feature_names_in_ = np.array(NUMERIC_FEATURES + ["language", "location"])

        def predict(self, features):
            return np.full(len(features), 50.0)

    train = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=10),
        "ticket_price_rs": [100] * 10,
        "days_since_release": [5] * 10,
        "star_rating": [4.0] * 10,
        "show_hour": [18] * 10,
        "screen_seats": [100] * 10,
        "distance_to_metro_km": [2.0] * 10,
        "language": ["Hindi"] * 10,
        "location": ["City Centre"] * 10,
        "occupancy_pct": [60.0] * 10,
    })

    later = pd.DataFrame({
        "date": pd.date_range("2025-02-01", periods=10),
        "ticket_price_rs": [120] * 10,
        "days_since_release": [8] * 10,
        "star_rating": [3.5] * 10,
        "show_hour": [20] * 10,
        "screen_seats": [120] * 10,
        "distance_to_metro_km": [3.0] * 10,
        "language": ["Hindi"] * 10,
        "location": [
            "City Centre", "City Centre", "City Centre", "City Centre",
            "City Centre", "City Centre", "City Centre",
            "City Centre", "Mall", "Highway",
        ],
        "occupancy_pct": [
            60.0, 60.0, 60.0, 60.0, 60.0,
            60.0, 60.0, 60.0, 70.0, 80.0,
        ],
    })

    result = calculate_monitoring(train, later, DummyModel())

    assert set(result["psi"]) == set(NUMERIC_FEATURES)
    assert result["mae_by_group"]["City Centre"] == pytest.approx(10.0)
    assert result["mae_by_group"]["Mall"] == pytest.approx(20.0)
    assert result["mae_by_group"]["Highway"] == pytest.approx(30.0)
    assert result["worst_served_group"] == "Highway"
