"""Fine-tune DistilBERT for support ticket classification."""

import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from tickets_data import LABELS

# Define the pretrained model and initial training settings.
MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 64
BATCH_SIZE = 8
EPOCHS = 4

HEAD_LEARNING_RATE = 0.001
FULL_LEARNING_RATE = 0.00005

DEVICE = torch.device("cpu")

# Create consistent mappings between queue names and numeric labels.
LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}


# Set random seeds to support reproducible training.
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


# Load the pretrained DistilBERT tokenizer.
def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


# Convert support messages into tokenized training examples.
class TicketDataset(Dataset):
    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer,
        max_length: int = MAX_LENGTH,
    ):
        # Tokenize messages without padding to the maximum length.
        self.encodings = tokenizer(
            data["text"].tolist(),
            truncation=True,
            max_length=max_length,
            padding=False,
        )

        # Convert text labels into numerical class IDs.
        self.labels = [LABEL2ID[label] for label in data["label"]]

    # Return the number of messages in the dataset.
    def __len__(self):
        return len(self.labels)

    # Return one tokenized message and its numerical label.
    def __getitem__(self, index):
        item = {key: values[index] for key, values in self.encodings.items()}

        item["labels"] = self.labels[index]

        return item


# Create a reproducible DataLoader with dynamic batch padding.
def create_dataloader(
    data: pd.DataFrame,
    tokenizer,
    seed: int,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    max_length: int = MAX_LENGTH,
) -> DataLoader:
    # Create the tokenized dataset.
    dataset = TicketDataset(
        data,
        tokenizer,
        max_length=max_length,
    )

    # Pad each batch only to its longest tokenized message.
    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )

    # Seed the generator used for batch shuffling.
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        generator=generator,
        num_workers=0,
    )


# Load DistilBERT and configure its trainable parameters.
def build_model(variant: str, seed: int):
    # Reject unsupported fine-tuning variants.
    if variant not in {"head_only", "full"}:
        raise ValueError("Variant must be 'head_only' or 'full'.")

    # Seed the initialization of the classification head.
    set_seed(seed)

    # Load the pretrained body and four-class head.
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        use_safetensors=True,
    )

    # Freeze the pretrained body for head-only training.
    if variant == "head_only":
        for parameter in model.distilbert.parameters():
            parameter.requires_grad = False

    # Enable all parameters for full fine-tuning.
    else:
        for parameter in model.parameters():
            parameter.requires_grad = True

    return model.to(DEVICE)


# Train the model for one complete epoch.
def train_one_epoch(
    model,
    dataloader: DataLoader,
    optimizer,
) -> float:
    model.train()

    # Disable dropout in the frozen body during head-only training.
    if not any(p.requires_grad for p in model.distilbert.parameters()):
        model.distilbert.eval()

    total_loss = 0.0
    total_examples = 0

    # Process each training batch.
    for batch in dataloader:
        batch = {key: value.to(DEVICE) for key, value in batch.items()}

        # Clear gradients from the previous batch.
        optimizer.zero_grad()

        # Perform the forward pass and calculate loss.
        outputs = model(**batch)
        loss = outputs.loss

        # Calculate gradients and update trainable parameters.
        loss.backward()
        optimizer.step()

        # Accumulate loss weighted by the number of examples.
        number_of_examples = batch["labels"].size(0)

        total_loss += loss.item() * number_of_examples
        total_examples += number_of_examples

    return total_loss / total_examples


# Generate class predictions without updating model weights.
def predict_labels(
    model,
    dataloader: DataLoader,
) -> list[str]:
    model.eval()
    predictions = []

    # Disable gradient calculation during prediction.
    with torch.no_grad():
        for batch in dataloader:
            inputs = {
                key: value.to(DEVICE) for key, value in batch.items() if key != "labels"
            }

            outputs = model(**inputs)

            # Select the class with the highest score.
            predicted_ids = outputs.logits.argmax(dim=1)

            predictions.extend(
                ID2LABEL[index] for index in predicted_ids.cpu().tolist()
            )

    return predictions


# Calculate validation accuracy without fitting the model.
def evaluate_accuracy(
    model,
    dataloader: DataLoader,
) -> float:
    model.eval()

    actual_labels = []
    predicted_labels = []

    # Generate predictions and collect their corresponding labels.
    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].tolist()

            inputs = {
                key: value.to(DEVICE) for key, value in batch.items() if key != "labels"
            }

            outputs = model(**inputs)
            predicted_ids = outputs.logits.argmax(dim=1)

            actual_labels.extend(labels)
            predicted_labels.extend(predicted_ids.cpu().tolist())

    return float(accuracy_score(actual_labels, predicted_labels))


# Train one DistilBERT variant and record its epoch history.
def train_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    variant: str,
    seed: int,
    learning_rate: float,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
):
    # Reject invalid training settings.
    if epochs < 1:
        raise ValueError("Epochs must be at least one.")

    if batch_size < 1:
        raise ValueError("Batch size must be at least one.")

    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    if train.empty or validation.empty:
        raise ValueError("Training and validation data must not be empty.")

    # Initialize the tokenizer and model.
    tokenizer = load_tokenizer()
    model = build_model(variant, seed)

    # Create reproducible training and validation batches.
    train_loader = create_dataloader(
        train,
        tokenizer,
        seed=seed,
        batch_size=batch_size,
        shuffle=True,
    )

    validation_loader = create_dataloader(
        validation,
        tokenizer,
        seed=seed,
        batch_size=batch_size,
        shuffle=False,
    )

    # Optimize only parameters that are allowed to learn.
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
    )

    history = []

    # Train the model and evaluate it after every epoch.
    for epoch in range(1, epochs + 1):
        training_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
        )

        validation_accuracy = evaluate_accuracy(
            model,
            validation_loader,
        )

        # Store the results for this epoch.
        history.append(
            {
                "epoch": epoch,
                "train_loss": training_loss,
                "val_accuracy": validation_accuracy,
            }
        )

        # Display the required training and validation metrics.
        print(
            f"Variant: {variant} | "
            f"Seed: {seed} | "
            f"Epoch: {epoch}/{epochs} | "
            f"Train loss: {training_loss:.4f} | "
            f"Val accuracy: {validation_accuracy:.4f}",
            flush=True,
        )

    return model, tokenizer, pd.DataFrame(history)


# Predict the probability of every queue for one message.
def predict_probabilities(
    text: str,
    model,
    tokenizer,
) -> dict[str, float]:
    # Reject empty or whitespace-only messages.
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter a support message.")

    # Tokenize the message using the same truncation settings.
    inputs = tokenizer(
        text.strip(),
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    model.eval()

    # Convert the model's logits into class probabilities.
    with torch.no_grad():
        outputs = model(**inputs)

        probabilities = (
            torch.softmax(
                outputs.logits,
                dim=1,
            )[0]
            .cpu()
            .tolist()
        )

    # Return a probability for every support queue.
    return {
        ID2LABEL[index]: float(probability)
        for index, probability in enumerate(probabilities)
    }
