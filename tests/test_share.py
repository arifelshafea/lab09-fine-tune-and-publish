"""Tests for model saving, reloading and model card generation."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from finetune import (
    build_model,
    create_dataloader,
    load_tokenizer,
    predict_probabilities,
    train_one_epoch,
)
from share import (
    load_saved_model,
    save_model,
    write_model_card,
)
from tickets_data import LABELS


# Verify that a trained model produces identical predictions after reloading.
def test_saved_model_reloads_with_same_predictions(tmp_path):
    tokenizer = load_tokenizer()
    model = build_model("head_only", seed=42)

    # Create a tiny training dataset.
    data = pd.DataFrame(
        {
            "text": [
                "There is an unexpected payment.",
                "The bicycle wheel is damaged.",
                "The parking rack is not working.",
                "I cannot access my profile.",
            ],
            "label": LABELS,
        }
    )

    loader = create_dataloader(
        data,
        tokenizer,
        seed=42,
        batch_size=4,
        shuffle=False,
    )

    # Train the classification head for one epoch.
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.001,
    )

    train_one_epoch(model, loader, optimizer)

    # Record predictions before saving.
    messages = [
        "I need help with a payment.",
        "The bicycle needs repair.",
        "The rental location is unavailable.",
        "I cannot access my membership.",
    ]

    before = [predict_probabilities(text, model, tokenizer) for text in messages]

    # Save the trained model in a temporary directory.
    output_dir = tmp_path / "saved_model"

    save_model(model, tokenizer, output_dir)

    assert (output_dir / "model.safetensors").is_file()
    assert (output_dir / "config.json").is_file()
    assert (output_dir / "tokenizer.json").is_file()

    del model, optimizer

    # Reload the saved model and tokenizer.
    reloaded_model, reloaded_tokenizer = load_saved_model(output_dir)

    # Verify that the label mappings are preserved.
    assert reloaded_model.config.id2label == dict(enumerate(LABELS))

    # Compare probabilities before and after saving.
    for text, expected in zip(messages, before, strict=True):
        actual = predict_probabilities(
            text,
            reloaded_model,
            reloaded_tokenizer,
        )

        assert set(actual) == set(LABELS)

        assert actual == pytest.approx(
            expected,
            rel=1e-6,
            abs=1e-7,
        )


# Verify that the generated model card contains all required sections.
def test_model_card_required_headings(tmp_path):
    with Path("reports/final.json").open(
        encoding="utf-8",
    ) as file:
        results = json.load(file)

    card_path = write_model_card(results, tmp_path)

    assert card_path.is_file()

    content = card_path.read_text(encoding="utf-8")

    required_headings = [
        "## Intended use",
        "## Training data",
        "## Results",
        "## Limitations",
    ]

    for heading in required_headings:
        assert heading in content

    # Verify the metadata and required disclosures.
    assert content.startswith("---\n")
    assert "license: apache-2.0" in content
    assert "base_model: distilbert/distilbert-base-uncased" in content
    assert "pipeline_tag: text-classification" in content
    assert "invented" in content.lower()
    assert "AI drafting assistance" in content


# Verify that the model card reports actual evaluation results.
def test_model_card_contains_actual_results(tmp_path):
    with Path("reports/final.json").open(
        encoding="utf-8",
    ) as file:
        results = json.load(file)

    card_path = write_model_card(results, tmp_path)
    content = card_path.read_text(encoding="utf-8")

    # Verify that all three comparison methods are documented.
    assert "Most common label" in content
    assert "TF-IDF + Logistic Regression" in content
    assert "DistilBERT full fine-tuning" in content

    # Verify the selected training sample size.
    sample_size = results["selected_model"]["sample_size"]

    assert f"Selected training sample: {sample_size}" in content

    # Verify the reported scores for every method.
    for method in ["majority", "tfidf", "full"]:
        for dataset in ["validation", "test", "own_messages"]:
            metrics = results[dataset][method]

            assert f"{metrics['accuracy']:.2%}" in content
            assert f"{metrics['macro_f1']:.4f}" in content


# Verify that loading a nonexistent model raises a clear error.
def test_missing_model_raises_error(tmp_path):
    missing_model = tmp_path / "missing_model"

    with pytest.raises(
        FileNotFoundError,
        match="Saved model weights not found",
    ):
        load_saved_model(missing_model)
