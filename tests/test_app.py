"""Tests for the Gradio ticket classification application."""

import pytest

import app
from app import classify_ticket
from finetune import build_model, load_tokenizer
from tickets_data import LABELS


# Verify that the application returns four valid probability scores.
def test_classify_ticket_returns_all_scores(monkeypatch):
    model = build_model("head_only", seed=42)
    tokenizer = load_tokenizer()

    # Use a test model instead of the saved final model.
    monkeypatch.setattr(
        "app.get_model",
        lambda: (model, tokenizer),
    )

    scores, status = classify_ticket("The brakes on my bicycle are broken.")

    # Verify that all four queues are returned.
    assert len(scores) == 4
    assert set(scores) == set(LABELS)

    # Verify that all scores are valid probabilities.
    assert all(0 <= score <= 1 for score in scores.values())

    # Verify that probabilities sum to one.
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-6)

    assert status == "Classification completed."


# Verify that empty messages return a friendly status message.
@pytest.mark.parametrize("message", ["", "   ", "\t\n"])
def test_empty_message_returns_clear_message(message, monkeypatch):
    # Ensure that empty input does not trigger model loading.
    def unexpected_model_load():
        pytest.fail("Model should not load for empty input.")

    monkeypatch.setattr("app.get_model", unexpected_model_load)

    scores, status = classify_ticket(message)

    assert scores is None
    assert status == "Please enter a support message."


# Verify that the application loads the selected Hugging Face model.
def test_load_model_from_hub(monkeypatch):
    model_id = "ariffatah/lakeshore-ticket-sorter-model"

    model = build_model("head_only", seed=42)
    tokenizer = load_tokenizer()

    monkeypatch.setattr(app, "MODEL", model_id)

    # Verify that the correct Hub repository is requested.
    def fake_tokenizer_loader(repository):
        assert repository == model_id
        return tokenizer

    def fake_model_loader(repository, **kwargs):
        assert repository == model_id
        assert kwargs["use_safetensors"] is True
        return model

    monkeypatch.setattr(
        app.AutoTokenizer,
        "from_pretrained",
        fake_tokenizer_loader,
    )

    monkeypatch.setattr(
        app.AutoModelForSequenceClassification,
        "from_pretrained",
        fake_model_loader,
    )

    # Clear the model cache before and after testing.
    app.get_model.cache_clear()

    try:
        loaded_model, loaded_tokenizer = app.get_model()

        assert loaded_model is model
        assert loaded_tokenizer is tokenizer
        assert not loaded_model.training

    finally:
        app.get_model.cache_clear()
