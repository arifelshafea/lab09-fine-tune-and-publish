"""Tests for classification metrics and experimental plots."""

import pandas as pd
import pytest

from evaluate import (
    calculate_metrics,
    plot_confusion_matrix,
    plot_learning_curve,
    summarize_results,
)
from tickets_data import LABELS


# Provide artificial results with known accuracy values.
@pytest.fixture
def example_results():
    return pd.DataFrame(
        {
            "method": ["tfidf"] * 3,
            "sample_size": [100] * 3,
            "seed": [42, 123, 2026],
            "val_accuracy": [0.70, 0.80, 0.90],
        }
    )


# Verify that perfect predictions produce perfect scores.
def test_perfect_predictions():
    metrics = calculate_metrics(LABELS, LABELS)

    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


# Verify that completely incorrect predictions produce zero scores.
def test_incorrect_predictions():
    predictions = LABELS[1:] + LABELS[:1]

    metrics = calculate_metrics(LABELS, predictions)

    assert metrics["accuracy"] == 0.0
    assert metrics["macro_f1"] == 0.0


# Verify that macro F1 includes all four classification labels.
def test_macro_f1_includes_all_labels():
    actual = LABELS
    predictions = ["billing"] * 4

    metrics = calculate_metrics(actual, predictions)

    assert metrics["accuracy"] == pytest.approx(0.25)
    assert metrics["macro_f1"] == pytest.approx(0.10)


# Verify the mean and range calculations across three seeds.
def test_summary_calculations(example_results):
    summary = summarize_results(example_results)

    assert len(summary) == 1

    row = summary.iloc[0]

    assert row["mean"] == pytest.approx(0.80)
    assert row["minimum"] == pytest.approx(0.70)
    assert row["maximum"] == pytest.approx(0.90)
    assert row["runs"] == 3


# Verify that the learning curve is saved as a valid PNG file.
def test_learning_curve_saved(example_results, tmp_path):
    output = tmp_path / "learning_curve.png"

    plot_learning_curve(example_results, output)

    assert output.is_file()
    assert output.stat().st_size > 0
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


# Verify that the confusion matrix is saved as a valid PNG file.
def test_confusion_matrix_saved(tmp_path):
    output = tmp_path / "confusion_matrix.png"

    plot_confusion_matrix(LABELS, LABELS, output)

    assert output.is_file()
    assert output.stat().st_size > 0
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
