"""Prepare fixed data splits and stratified training samples."""

import pandas as pd
from sklearn.model_selection import train_test_split

from tickets_data import make_tickets

# Define the fixed settings used throughout the project.
SPLIT_SEED = 42
SAMPLE_SIZES = (50, 100, 300)
EXPERIMENT_SEEDS = (42, 123, 2026)


# Create a stratified 60/20/20 split of the original dataset.
def split_data(seed: int = SPLIT_SEED):
    tickets = make_tickets()

    # Separate 60% for training and 40% for validation and testing.
    train, remaining = train_test_split(
        tickets,
        test_size=0.40,
        random_state=seed,
        stratify=tickets["label"],
    )

    # Divide the remaining 40% equally into validation and test sets.
    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        random_state=seed,
        stratify=remaining["label"],
    )

    # Reset row indexes while preserving the original ticket IDs.
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


# Draw a stratified sample exclusively from the training data.
def sample_training_data(
    train: pd.DataFrame,
    n: int,
    seed: int,
) -> pd.DataFrame:
    # Determine the number of different labels.
    number_of_labels = train["label"].nunique()

    # Reject sample sizes smaller than the number of labels.
    if n < number_of_labels:
        raise ValueError("Sample size must be at least the number of labels.")

    # Reject sample sizes larger than the training set.
    if n > len(train):
        raise ValueError("Sample size cannot exceed the training set size.")

    # Return the entire training set if all rows are requested.
    if n == len(train):
        return train.sample(
            frac=1,
            random_state=seed,
        ).reset_index(drop=True)

    # Ensure enough rows remain for stratified splitting.
    if len(train) - n < number_of_labels:
        raise ValueError("Too few remaining rows for stratified sampling.")

    # Select the requested number of rows using stratification.
    sample, _ = train_test_split(
        train,
        train_size=n,
        random_state=seed,
        stratify=train["label"],
    )

    # Ensure every label is represented in the selected sample.
    if sample["label"].nunique() != number_of_labels:
        raise ValueError("Sample size is too small to preserve all labels.")

    return sample.reset_index(drop=True)
