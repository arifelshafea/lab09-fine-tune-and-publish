"""Tests for experiment completeness, fairness and report saving."""

import pandas as pd
import pytest

from prepare import EXPERIMENT_SEEDS, SAMPLE_SIZES
from run_experiments import (
    METHODS,
    sample_fingerprint,
    save_csv,
    validate_results,
)


# Create a complete artificial experiment grid for testing.
@pytest.fixture
def complete_results():
    rows = []

    for size in SAMPLE_SIZES:
        for seed in EXPERIMENT_SEEDS:
            for method in METHODS:
                rows.append(
                    {
                        "method": method,
                        "sample_size": size,
                        "seed": seed,
                        "sample_fingerprint": f"{size}-{seed}",
                        "val_accuracy": 0.75,
                        "val_macro_f1": 0.70,
                    }
                )

    return pd.DataFrame(rows)


# Verify that a complete and fair experiment grid is accepted.
def test_valid_experiment_grid(complete_results):
    assert len(complete_results) == 36

    validate_results(complete_results)


# Verify that an incomplete experiment grid is rejected.
def test_missing_experiment_rejected(complete_results):
    incomplete = complete_results.iloc[:-1]

    with pytest.raises(ValueError, match="Expected 36 runs"):
        validate_results(incomplete)


# Verify that duplicate experiment combinations are rejected.
def test_duplicate_experiment_rejected(complete_results):
    results = complete_results.copy()

    results.iloc[-1] = results.iloc[0]

    with pytest.raises(
        ValueError,
        match="Duplicate experiment combinations",
    ):
        validate_results(results)


# Verify that a missing experiment method is detected.
def test_missing_method_rejected(complete_results):
    results = complete_results.copy()

    results.loc[0, "method"] = "unknown"

    with pytest.raises(ValueError, match="Missing experiment methods"):
        validate_results(results)


# Verify that methods using different training samples are rejected.
def test_unfair_training_samples_rejected(complete_results):
    results = complete_results.copy()

    results.loc[0, "sample_fingerprint"] = "different-sample"

    with pytest.raises(
        ValueError,
        match="different training samples",
    ):
        validate_results(results)


# Verify that invalid metric values are rejected.
@pytest.mark.parametrize(
    "column, value",
    [
        ("val_accuracy", -0.1),
        ("val_accuracy", 1.1),
        ("val_macro_f1", -0.1),
        ("val_macro_f1", 1.1),
        ("val_accuracy", float("nan")),
    ],
)
def test_invalid_metrics_rejected(complete_results, column, value):
    results = complete_results.copy()

    results.loc[0, column] = value

    with pytest.raises(ValueError, match="Invalid values"):
        validate_results(results)


# Verify that changing row order does not change the fingerprint.
def test_fingerprint_is_order_independent():
    first = pd.DataFrame({"ticket_id": [1, 2, 3]})
    second = pd.DataFrame({"ticket_id": [3, 1, 2]})

    assert sample_fingerprint(first) == sample_fingerprint(second)


# Verify that different ticket IDs produce different fingerprints.
def test_fingerprint_detects_different_samples():
    first = pd.DataFrame({"ticket_id": [1, 2, 3]})
    second = pd.DataFrame({"ticket_id": [1, 2, 4]})

    assert sample_fingerprint(first) != sample_fingerprint(second)


# Verify that report files are saved correctly.
def test_save_csv(tmp_path, complete_results):
    output = tmp_path / "reports" / "results.csv"

    save_csv(complete_results, output)

    assert output.is_file()

    saved = pd.read_csv(output)

    pd.testing.assert_frame_equal(saved, complete_results)

    # Ensure the temporary file was removed after saving.
    assert not output.with_suffix(".tmp").exists()
