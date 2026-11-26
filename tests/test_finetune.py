"""Tests for DistilBERT tokenization, training and reproducibility."""

import gc

import pandas as pd
import pytest
import torch

from finetune import (
    LABEL2ID,
    MAX_LENGTH,
    TicketDataset,
    build_model,
    create_dataloader,
    load_tokenizer,
    predict_labels,
    predict_probabilities,
    train_model,
    train_one_epoch,
)
from prepare import sample_training_data, split_data
from tickets_data import LABELS


# Reuse the pretrained tokenizer across tests.
@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


# Provide a tiny training sample and a small validation set.
@pytest.fixture(scope="module")
def tiny_data():
    train, validation, _ = split_data()

    sample = sample_training_data(train, 8, 42)

    small_validation = validation.sample(
        n=16,
        random_state=42,
    ).reset_index(drop=True)

    return sample, small_validation


# Release unused model memory after each test.
@pytest.fixture(autouse=True)
def cleanup_memory():
    yield
    gc.collect()


# Verify that long messages are truncated and labels are preserved.
def test_tokenization_truncates_and_preserves_labels(tokenizer):
    data = pd.DataFrame(
        {
            "text": [
                "Payment issue.",
                " ".join(["bicycle"] * 200),
            ],
            "label": ["billing", "bike_fault"],
        }
    )

    dataset = TicketDataset(data, tokenizer)

    assert len(dataset) == 2
    assert len(dataset[1]["input_ids"]) == MAX_LENGTH
    assert dataset[0]["labels"] == LABEL2ID["billing"]
    assert dataset[1]["labels"] == LABEL2ID["bike_fault"]


# Verify dynamic padding instead of padding to the maximum length.
def test_dynamic_padding(tokenizer):
    data = pd.DataFrame(
        {
            "text": [
                "Payment issue.",
                "My bicycle has a broken wheel.",
            ],
            "label": ["billing", "bike_fault"],
        }
    )

    dataset = TicketDataset(data, tokenizer)

    loader = create_dataloader(
        data,
        tokenizer,
        seed=42,
        batch_size=2,
    )

    batch = next(iter(loader))

    longest = max(len(dataset[index]["input_ids"]) for index in range(len(dataset)))

    assert batch["input_ids"].shape == (2, longest)
    assert batch["attention_mask"].shape == (2, longest)
    assert longest < MAX_LENGTH

    assert batch["labels"].tolist() == [
        LABEL2ID["billing"],
        LABEL2ID["bike_fault"],
    ]

    for index in range(len(dataset)):
        expected_length = len(dataset[index]["input_ids"])
        assert batch["attention_mask"][index].sum() == expected_length


# Verify that batch shuffling is reproducible.
def test_reproducible_batch_shuffling(tokenizer, tiny_data):
    train, _ = tiny_data

    first = create_dataloader(
        train,
        tokenizer,
        seed=42,
        batch_size=2,
        shuffle=True,
    )

    second = create_dataloader(
        train,
        tokenizer,
        seed=42,
        batch_size=2,
        shuffle=True,
    )

    for first_batch, second_batch in zip(
        first,
        second,
        strict=True,
    ):
        for key in first_batch:
            assert torch.equal(
                first_batch[key],
                second_batch[key],
            )


# Verify that only the classification head is trainable.
def test_head_only_freezes_body():
    model = build_model("head_only", seed=42)

    assert all(
        not parameter.requires_grad for parameter in model.distilbert.parameters()
    )

    assert all(
        parameter.requires_grad for parameter in model.pre_classifier.parameters()
    )

    assert all(parameter.requires_grad for parameter in model.classifier.parameters())


# Verify actual weight behavior during both training variants.
@pytest.mark.parametrize("variant", ["head_only", "full"])
def test_training_changes_expected_weights(variant, tiny_data):
    train, validation = tiny_data

    # Store copies of the original body and head weights.
    reference = build_model(variant, seed=42)

    body_before = [
        parameter.detach().clone() for parameter in reference.distilbert.parameters()
    ]

    head_before = [
        parameter.detach().clone() for parameter in reference.classifier.parameters()
    ]

    del reference
    gc.collect()

    learning_rate = 0.001 if variant == "head_only" else 0.00005

    # Train for only one epoch to keep the test inexpensive.
    model, _, history = train_model(
        train=train,
        validation=validation,
        variant=variant,
        seed=42,
        learning_rate=learning_rate,
        epochs=1,
        batch_size=4,
    )

    # Verify that the classification head changes.
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            head_before,
            model.classifier.parameters(),
            strict=True,
        )
    )

    # Determine whether each pretrained body tensor changed.
    body_changes = [
        not torch.equal(before, after)
        for before, after in zip(
            body_before,
            model.distilbert.parameters(),
            strict=True,
        )
    ]

    if variant == "head_only":
        assert not any(body_changes)
    else:
        assert any(body_changes)

    # Verify that the required epoch metrics were recorded.
    assert len(history) == 1
    assert history["epoch"].iloc[0] == 1
    assert history["train_loss"].iloc[0] > 0
    assert 0 <= history["val_accuracy"].iloc[0] <= 1


# Verify that the same seed reproduces a complete training run.
@pytest.mark.parametrize("variant", ["head_only", "full"])
def test_same_seed_repeats_training(variant, tiny_data):
    train, validation = tiny_data

    learning_rate = 0.001 if variant == "head_only" else 0.00005

    results = []

    # Train twice with identical data and settings.
    for _ in range(2):
        model, tokenizer, history = train_model(
            train=train,
            validation=validation,
            variant=variant,
            seed=42,
            learning_rate=learning_rate,
            epochs=1,
            batch_size=4,
        )

        loader = create_dataloader(
            validation,
            tokenizer,
            seed=42,
            batch_size=4,
        )

        predictions = predict_labels(model, loader)

        probabilities = predict_probabilities(
            "My bicycle needs repair.",
            model,
            tokenizer,
        )

        results.append(
            (
                history.copy(),
                predictions,
                probabilities,
            )
        )

        del model, tokenizer, loader
        gc.collect()

    # Compare the training histories and predictions.
    pd.testing.assert_frame_equal(
        results[0][0],
        results[1][0],
        check_exact=False,
        rtol=1e-6,
        atol=1e-7,
    )

    assert results[0][1] == results[1][1]

    assert results[0][2] == pytest.approx(
        results[1][2],
        abs=1e-6,
    )


# Verify that a fine-tuned model can memorize a very small batch.
def test_model_can_memorize_small_batch(tokenizer):
    data = pd.DataFrame(
        {
            "text": [
                "Unexpected money taken from my bank.",
                "The bicycle wheel is damaged.",
                "The docking area is completely occupied.",
                "I cannot access my personal profile.",
            ],
            "label": LABELS,
        }
    )

    model = build_model("head_only", seed=42)

    loader = create_dataloader(
        data,
        tokenizer,
        seed=42,
        batch_size=4,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.001,
    )

    # Repeatedly train on the same four messages.
    losses = []

    for _ in range(50):
        loss = train_one_epoch(model, loader, optimizer)
        losses.append(loss)

        predictions = predict_labels(model, loader)

        # Stop early when the model memorizes all four messages.
        if predictions == data["label"].tolist() and loss < 0.1:
            break

    # Require perfect classification of the tiny training batch.
    assert predictions == data["label"].tolist()
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.1


# Verify that an unsupported variant is rejected.
def test_invalid_model_variant():
    with pytest.raises(ValueError, match="Variant must be"):
        build_model("invalid", seed=42)


# Verify that invalid training settings are rejected.
@pytest.mark.parametrize(
    "settings, error_message",
    [
        ({"epochs": 0}, "Epochs must be"),
        ({"batch_size": 0}, "Batch size must be"),
        ({"learning_rate": 0}, "Learning rate must be"),
    ],
)
def test_invalid_training_settings(
    tiny_data,
    settings,
    error_message,
):
    train, validation = tiny_data

    parameters = {
        "variant": "head_only",
        "seed": 42,
        "learning_rate": 0.001,
        "epochs": 1,
        "batch_size": 4,
    }

    parameters.update(settings)

    with pytest.raises(ValueError, match=error_message):
        train_model(train, validation, **parameters)


# Verify that empty training or validation data is rejected.
@pytest.mark.parametrize("empty_part", ["train", "validation"])
def test_empty_training_data(tiny_data, empty_part):
    train, validation = tiny_data

    if empty_part == "train":
        train = train.iloc[:0]
    else:
        validation = validation.iloc[:0]

    with pytest.raises(ValueError, match="must not be empty"):
        train_model(
            train,
            validation,
            variant="head_only",
            seed=42,
            learning_rate=0.001,
            epochs=1,
        )
