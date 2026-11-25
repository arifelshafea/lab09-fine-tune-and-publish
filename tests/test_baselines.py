"""Tests for the majority and TF-IDF baseline models."""

import pytest
from sklearn.metrics import accuracy_score

from baselines import train_baselines
from prepare import SAMPLE_SIZES, sample_training_data, split_data
from tickets_data import LABELS


# Provide the fixed training and validation datasets.
@pytest.fixture(scope="module")
def prepared_data():
    train, validation, _ = split_data()
    return train, validation


# Verify that both required baseline models are returned.
def test_both_baselines_created(prepared_data):
    train, _ = prepared_data
    sample = sample_training_data(train, 100, 42)

    models = train_baselines(sample, 42)

    assert set(models) == {"majority", "tfidf"}


# Verify that the majority baseline predicts the most frequent label.
def test_majority_predicts_most_common_label(prepared_data):
    train, validation = prepared_data
    sample = sample_training_data(train, 100, 42)

    models = train_baselines(sample, 42)
    expected_label = sample["label"].value_counts().idxmax()

    predictions = models["majority"].predict(validation["text"])

    assert len(predictions) == len(validation)
    assert set(predictions) == {expected_label}


# Verify that TF-IDF beats the majority baseline at every sample size.
@pytest.mark.parametrize("size", SAMPLE_SIZES)
def test_tfidf_beats_majority(prepared_data, size):
    train, validation = prepared_data
    sample = sample_training_data(train, size, 42)

    models = train_baselines(sample, 42)

    majority_predictions = models["majority"].predict(validation["text"])
    tfidf_predictions = models["tfidf"].predict(validation["text"])

    majority_accuracy = accuracy_score(
        validation["label"],
        majority_predictions,
    )
    tfidf_accuracy = accuracy_score(
        validation["label"],
        tfidf_predictions,
    )

    assert tfidf_accuracy > majority_accuracy


# Verify that predictions contain only valid queue labels.
@pytest.mark.parametrize("method", ["majority", "tfidf"])
def test_predictions_have_valid_labels(prepared_data, method):
    train, validation = prepared_data
    sample = sample_training_data(train, 100, 42)

    models = train_baselines(sample, 42)
    predictions = models[method].predict(validation["text"])

    assert len(predictions) == len(validation)
    assert set(predictions).issubset(set(LABELS))


# Verify that TF-IDF predictions are reproducible.
def test_tfidf_reproducibility(prepared_data):
    train, validation = prepared_data
    sample = sample_training_data(train, 100, 42)

    first = train_baselines(sample, 42)
    second = train_baselines(sample, 42)

    first_predictions = first["tfidf"].predict(validation["text"])
    second_predictions = second["tfidf"].predict(validation["text"])

    assert (first_predictions == second_predictions).all()


# Verify that TF-IDF learns vocabulary only from training messages.
def test_tfidf_vocabulary_uses_training_only(prepared_data):
    train, validation = prepared_data
    sample = sample_training_data(train, 100, 42)

    models = train_baselines(sample, 42)
    vectorizer = models["tfidf"].named_steps["tfidf"]

    analyzer = vectorizer.build_analyzer()

    # Collect all tokens appearing in the training sample.
    training_tokens = {
        token for message in sample["text"] for token in analyzer(message)
    }

    # Collect all tokens appearing in the validation set.
    validation_tokens = {
        token for message in validation["text"] for token in analyzer(message)
    }

    validation_only_tokens = validation_tokens - training_tokens
    vocabulary = set(vectorizer.vocabulary_)

    # Ensure that the test has unseen validation tokens to check.
    assert validation_only_tokens

    # Confirm that validation-only tokens were not learned.
    assert vocabulary == training_tokens
    assert vocabulary.isdisjoint(validation_only_tokens)
