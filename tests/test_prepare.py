"""Tests for dataset splitting and stratified sampling."""

import pandas as pd
import pytest

from prepare import (
    EXPERIMENT_SEEDS,
    SAMPLE_SIZES,
    sample_training_data,
    split_data,
)
from tickets_data import LABELS, make_tickets


# Provide the fixed dataset split for the sampling tests.
@pytest.fixture
def training_data():
    train, _, _ = split_data()
    return train


# Verify split sizes and row separation across multiple seeds.
@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_split_sizes_and_no_overlap(seed):
    train, validation, test = split_data(seed)

    assert len(train) == 720
    assert len(validation) == 240
    assert len(test) == 240

    train_ids = set(train["ticket_id"])
    validation_ids = set(validation["ticket_id"])
    test_ids = set(test["ticket_id"])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    # Ensure every original ticket appears in exactly one split.
    original_ids = set(make_tickets()["ticket_id"])
    assert train_ids | validation_ids | test_ids == original_ids


# Verify that each split preserves the original label proportions.
@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_split_is_stratified(seed):
    original = make_tickets()
    original_proportions = original["label"].value_counts(normalize=True)

    for part in split_data(seed):
        proportions = part["label"].value_counts(normalize=True)

        assert set(part["label"]) == set(LABELS)

        for label in LABELS:
            assert abs(proportions[label] - original_proportions[label]) < 0.02


# Verify that the default split is reproducible.
def test_split_is_reproducible():
    first_split = split_data()
    second_split = split_data()

    for first, second in zip(first_split, second_split, strict=True):
        pd.testing.assert_frame_equal(first, second)


# Verify every planned sample size and experiment seed.
@pytest.mark.parametrize("size", SAMPLE_SIZES)
@pytest.mark.parametrize("seed", EXPERIMENT_SEEDS)
def test_sample_size_labels_and_membership(training_data, size, seed):
    sample = sample_training_data(training_data, size, seed)

    assert len(sample) == size
    assert set(sample["label"]) == set(LABELS)
    assert sample["ticket_id"].is_unique

    assert set(sample["ticket_id"]).issubset(set(training_data["ticket_id"]))

    # Check that the sample preserves training label proportions.
    original_proportions = training_data["label"].value_counts(normalize=True)
    sample_proportions = sample["label"].value_counts(normalize=True)

    for label in LABELS:
        assert abs(sample_proportions[label] - original_proportions[label]) <= 1 / size


# Verify that the same sampling seed produces identical rows.
def test_sampling_is_reproducible(training_data):
    first = sample_training_data(training_data, 100, 42)
    second = sample_training_data(training_data, 100, 42)

    pd.testing.assert_frame_equal(first, second)


# Verify that different seeds produce different training samples.
def test_different_seeds_change_sample(training_data):
    first = sample_training_data(training_data, 100, 42)
    second = sample_training_data(training_data, 100, 123)

    assert set(first["ticket_id"]) != set(second["ticket_id"])


# Verify that requesting all training rows preserves every ticket.
def test_full_training_sample(training_data):
    sample = sample_training_data(
        training_data,
        len(training_data),
        42,
    )

    assert len(sample) == len(training_data)
    assert sample["ticket_id"].is_unique
    assert set(sample["ticket_id"]) == set(training_data["ticket_id"])


# Verify that invalid sample sizes raise meaningful errors.
@pytest.mark.parametrize(
    "size, error_message",
    [
        (-1, "at least the number of labels"),
        (0, "at least the number of labels"),
        (3, "at least the number of labels"),
        (721, "cannot exceed the training set size"),
        (717, "Too few remaining rows"),
        (718, "Too few remaining rows"),
        (719, "Too few remaining rows"),
    ],
)
def test_invalid_sample_sizes(training_data, size, error_message):
    with pytest.raises(ValueError, match=error_message):
        sample_training_data(training_data, size, 42)
