"""Save, reload and document the fine-tuned ticket classification model."""

import json
from pathlib import Path

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from finetune import DEVICE, MODEL_NAME

# Define the default model and report locations.
MODEL_DIR = Path("model")
FINAL_RESULTS_PATH = Path("reports/final.json")


# Save the trained model and tokenizer for future use.
def save_model(
    model,
    tokenizer,
    output_dir: str | Path = MODEL_DIR,
) -> None:
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(
        output_dir,
        safe_serialization=True,
    )

    tokenizer.save_pretrained(output_dir)


# Reload a previously saved model and tokenizer.
def load_saved_model(
    model_dir: str | Path = MODEL_DIR,
):
    model_dir = Path(model_dir)

    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"Saved model weights not found in {model_dir}.")

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=True,
    )

    model.to(DEVICE)
    model.eval()

    return model, tokenizer


# Generate the model card using the recorded final results.
def write_model_card(
    results: dict,
    output_dir: str | Path = MODEL_DIR,
) -> Path:
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    settings = results["selected_model"]
    sizes = results["dataset_sizes"]

    # Define the display names used in the comparison table.
    method_names = {
        "majority": "Most common label",
        "tfidf": "TF-IDF + Logistic Regression",
        "full": "DistilBERT full fine-tuning",
    }

    # Build the results table from the actual evaluation scores.
    table_rows = []

    for method, name in method_names.items():
        validation = results["validation"][method]
        test = results["test"][method]
        own = results["own_messages"][method]

        table_rows.append(
            f"| {name} | "
            f"{validation['accuracy']:.2%} | "
            f"{validation['macro_f1']:.4f} | "
            f"{test['accuracy']:.2%} | "
            f"{test['macro_f1']:.4f} | "
            f"{own['accuracy']:.2%} | "
            f"{own['macro_f1']:.4f} |"
        )

    results_table = "\n".join(table_rows)

    # Write the model card with the required metadata and headings.
    card = f"""---
license: apache-2.0
base_model: {MODEL_NAME}
pipeline_tag: text-classification
language:
- en
tags:
- distilbert
- ticket-classification
- bike-share
---

# Lakeshore Ticket Sorter

## Intended use

This model classifies short English support messages for a fictional
bike-sharing service into four queues:

- billing
- bike_fault
- station
- account

It is an educational demonstration of text classification and transfer
learning. It is intended to suggest a support queue, not to replace
human review or make automated customer service decisions.

## Training data

The training data was invented using the supplied tickets_data.py
generator. It contains synthetic support messages with four labels.

The original dataset contains 1,200 messages and was divided into
a fixed stratified 60/20/20 split.

- Training pool: {sizes["training_pool"]} messages
- Selected training sample: {settings["sample_size"]} messages
- Validation set: {sizes["validation"]} messages
- Test set: {sizes["test"]} messages
- Separate evaluation set: {sizes["own_messages"]} messages

The separate messages were prepared with AI drafting assistance
and reserved exclusively for final evaluation.

The model was fully fine-tuned using these settings:

- Training seed: {settings["training_seed"]}
- Split seed: {settings["split_seed"]}
- Learning rate: {settings["learning_rate"]}
- Epochs: {settings["epochs"]}
- Batch size: {settings["batch_size"]}
- Maximum token length: {settings["max_length"]}
- Optimizer: AdamW

The learning rate and epoch count were selected using validation
data only.

## Results

All three methods were trained on the same
{settings["sample_size"]} training examples and evaluated on
identical validation, test and separate evaluation rows.

| Method | Validation accuracy | Validation macro F1 | \
Test accuracy | Test macro F1 | Own-message accuracy | Own-message macro F1 |
|---|---:|---:|---:|---:|---:|---:|
{results_table}

The final model was selected using validation accuracy before
evaluating the held-out test set.

## Limitations

The training text was invented and does not represent actual
customer support records.

The generated dataset contains repeated sentence patterns, vague
messages, mixed topics and spelling errors.

Some vague messages cannot be classified reliably from their text
alone because their assigned labels are not inferable.

Performance decreased on the 40 separate messages, suggesting
that the generated dataset may overestimate real-world performance.

The separate evaluation dataset is small and is not a substitute
for evaluation on actual customer messages.

The model was trained on English messages only. Its performance
on other languages has not been established.

The output scores are not calibrated confidence estimates.
Human review is recommended before using the model in a real
customer support workflow.
"""

    # Save the model card as the model repository README.
    card_path = output_dir / "README.md"

    card_path.write_text(
        card,
        encoding="utf-8",
    )

    return card_path


# Generate the model card for the already saved final model.
def main():
    with FINAL_RESULTS_PATH.open(
        encoding="utf-8",
    ) as file:
        results = json.load(file)

    card_path = write_model_card(results)

    print("Model card saved to:", card_path)
    print("SUCCESS: Model card generated!")


# Run the model card generator when executed directly.
if __name__ == "__main__":
    main()
