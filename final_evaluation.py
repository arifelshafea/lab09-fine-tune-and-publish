"""Evaluate the selected models on the reserved evaluation datasets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import train_baselines
from evaluate import calculate_metrics, plot_confusion_matrix
from finetune import (
    BATCH_SIZE,
    EPOCHS,
    FULL_LEARNING_RATE,
    MAX_LENGTH,
    MODEL_NAME,
    create_dataloader,
    predict_labels,
    train_model,
)
from prepare import SPLIT_SEED, sample_training_data, split_data
from run_experiments import sample_fingerprint, validate_results
from share import save_model, write_model_card
from tickets_data import LABELS

# Define the final configuration selected using validation only.
FINAL_METHOD = "full"
FINAL_SAMPLE_SIZE = 300
FINAL_SEED = 42

REPORTS_DIR = Path("reports")
MODEL_DIR = Path("model")
OWN_MESSAGES_PATH = Path("data/own_messages.csv")
FINAL_RESULTS_PATH = REPORTS_DIR / "final.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"


# Load and validate the separate original-message dataset.
def load_own_messages() -> pd.DataFrame:
    data = pd.read_csv(OWN_MESSAGES_PATH)

    if data.columns.tolist() != ["text", "label"]:
        raise ValueError("Original messages must have text and label columns.")

    if len(data) != 40:
        raise ValueError("Expected exactly 40 original messages.")

    if data.isna().any().any():
        raise ValueError("Original messages contain missing values.")

    if not data["text"].str.strip().ne("").all():
        raise ValueError("Original messages contain empty text.")

    if set(data["label"]) != set(LABELS):
        raise ValueError("Original messages contain incorrect labels.")

    if not data["label"].value_counts().eq(10).all():
        raise ValueError("Expected exactly 10 messages per label.")

    return data


# Evaluate DistilBERT on a dataset without updating model weights.
def evaluate_distilbert(model, tokenizer, data):
    loader = create_dataloader(
        data,
        tokenizer,
        seed=FINAL_SEED,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    predictions = predict_labels(model, loader)

    metrics = calculate_metrics(
        data["label"],
        predictions,
    )

    return metrics, predictions


# Display the final evaluation metrics in a readable table.
def display_results(results: dict, title: str) -> None:
    table = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(table.round(4).to_string())


# Run the final evaluation using the previously selected configuration.
def main():
    # Create the required output directories.
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load the completed validation experiments.
    results = pd.read_csv(REPORTS_DIR / "results.csv")
    validate_results(results)

    # Recreate the fixed split and selected training sample.
    train, validation, test = split_data()

    sample = sample_training_data(
        train,
        FINAL_SAMPLE_SIZE,
        FINAL_SEED,
    )

    fingerprint = sample_fingerprint(sample)

    # Verify that the final sample matches the recorded experiments.
    selected = results[
        (results["sample_size"] == FINAL_SAMPLE_SIZE) & (results["seed"] == FINAL_SEED)
    ]

    if len(selected) != 4:
        raise ValueError("Selected validation runs are incomplete.")

    if not selected["sample_fingerprint"].eq(fingerprint).all():
        raise ValueError("Final training sample does not match experiments.")

    print("=" * 60)
    print("FINAL SELECTED MODEL")
    print("=" * 60)
    print("Method:", FINAL_METHOD)
    print("Training examples:", len(sample))
    print("Training seed:", FINAL_SEED)
    print("Learning rate:", FULL_LEARNING_RATE)
    print("Epochs:", EPOCHS)
    print("Training sample fingerprint:", fingerprint)

    # Retrain the selected model using the fixed configuration.
    model, tokenizer, history = train_model(
        train=sample,
        validation=validation,
        variant=FINAL_METHOD,
        seed=FINAL_SEED,
        learning_rate=FULL_LEARNING_RATE,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
    )

    # Fit both baselines on exactly the same training sample.
    baselines = train_baselines(sample, FINAL_SEED)

    validation_results = {}

    # Verify the reproduced baseline validation metrics.
    for method, baseline in baselines.items():
        predictions = baseline.predict(validation["text"])

        validation_results[method] = calculate_metrics(
            validation["label"],
            predictions,
        )

    # Verify the reproduced DistilBERT validation metrics.
    validation_results[FINAL_METHOD], _ = evaluate_distilbert(
        model,
        tokenizer,
        validation,
    )

    # Require the retrained models to match their recorded validation scores.
    for method, metrics in validation_results.items():
        recorded = selected[selected["method"] == method].iloc[0]

        for metric, value in metrics.items():
            expected = recorded[f"val_{metric}"]

            if not np.isclose(value, expected, rtol=0, atol=1e-8):
                raise ValueError(
                    f"Validation reproducibility failed for {method}: " f"{metric}."
                )

    display_results(
        validation_results,
        "REPRODUCED VALIDATION RESULTS",
    )

    print("\nValidation reproducibility: PASSED")

    # Load the external evaluation messages only after model selection.
    own_messages = load_own_messages()

    # Save the exact selected model and its tokenizer.
    save_model(model, tokenizer, MODEL_DIR)
    print("\nSelected model saved to:", MODEL_DIR)

    test_results = {}
    own_results = {}

    # Perform the final evaluation of both baselines.
    for method, baseline in baselines.items():
        test_predictions = baseline.predict(test["text"])

        test_results[method] = calculate_metrics(
            test["label"],
            test_predictions,
        )

        own_predictions = baseline.predict(own_messages["text"])

        own_results[method] = calculate_metrics(
            own_messages["label"],
            own_predictions,
        )

    # Evaluate the selected DistilBERT model on the test set.
    test_results[FINAL_METHOD], test_predictions = evaluate_distilbert(
        model,
        tokenizer,
        test,
    )

    # Evaluate the selected model on the 40 original messages.
    own_results[FINAL_METHOD], _ = evaluate_distilbert(
        model,
        tokenizer,
        own_messages,
    )

    # Save the selected model's test confusion matrix.
    plot_confusion_matrix(
        test["label"],
        test_predictions,
        CONFUSION_MATRIX_PATH,
        title="Full DistilBERT: Test Confusion Matrix",
    )

    # Collect the final configuration and evaluation results.
    final_results = {
        "selected_model": {
            "base_model": MODEL_NAME,
            "method": FINAL_METHOD,
            "sample_size": FINAL_SAMPLE_SIZE,
            "split_seed": SPLIT_SEED,
            "training_seed": FINAL_SEED,
            "learning_rate": FULL_LEARNING_RATE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "max_length": MAX_LENGTH,
            "sample_fingerprint": fingerprint,
        },
        "dataset_sizes": {
            "training_pool": len(train),
            "training_sample": len(sample),
            "validation": len(validation),
            "test": len(test),
            "own_messages": len(own_messages),
        },
        "validation": validation_results,
        "test": test_results,
        "own_messages": own_results,
        "training_history": history.to_dict(orient="records"),
    }

    # Save the complete final evaluation report.
    with FINAL_RESULTS_PATH.open("w", encoding="utf-8") as file:
        json.dump(final_results, file, indent=2)
        file.write("\n")

    # Generate the model card using the final evaluation results.
    card_path = write_model_card(final_results, MODEL_DIR)

    print("\nModel card saved to:", card_path)

    # Display the final evaluation results.
    display_results(
        test_results,
        "FINAL HELD-OUT TEST RESULTS",
    )

    display_results(
        own_results,
        "ORIGINAL 40 MESSAGES RESULTS",
    )

    print("\nReports saved:")
    print(FINAL_RESULTS_PATH)
    print(CONFUSION_MATRIX_PATH)

    print("\nSUCCESS: Final evaluation completed!")


# Run the final evaluation when executed directly.
if __name__ == "__main__":
    main()
