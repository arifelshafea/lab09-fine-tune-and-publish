"""Select DistilBERT training settings using validation data only."""

import gc
import time
from pathlib import Path

import pandas as pd

from finetune import BATCH_SIZE, train_model
from prepare import sample_training_data, split_data

# Define the controlled hyperparameter experiment.
TUNING_SEED = 42
TUNING_SAMPLE_SIZE = 100
TUNING_EPOCHS = 5

LEARNING_RATES = {
    "head_only": (0.001, 0.0005),
    "full": (0.00005, 0.00002),
}

REPORTS_DIR = Path("reports")


# Compare learning rates and epoch counts using validation accuracy.
def main():
    # Create the fixed split and one shared training sample.
    train, validation, _ = split_data()

    sample = sample_training_data(
        train,
        TUNING_SAMPLE_SIZE,
        TUNING_SEED,
    )

    results = []

    # Evaluate each variant and learning rate.
    for variant, learning_rates in LEARNING_RATES.items():
        for learning_rate in learning_rates:
            print("\n" + "=" * 60)
            print(f"Variant: {variant}")
            print(f"Learning rate: {learning_rate}")
            print("=" * 60)

            start_time = time.perf_counter()

            # Train using only the selected training rows.
            model, tokenizer, history = train_model(
                train=sample,
                validation=validation,
                variant=variant,
                seed=TUNING_SEED,
                learning_rate=learning_rate,
                epochs=TUNING_EPOCHS,
                batch_size=BATCH_SIZE,
            )

            elapsed = time.perf_counter() - start_time

            # Record the results of every epoch.
            history["variant"] = variant
            history["learning_rate"] = learning_rate
            history["sample_size"] = TUNING_SAMPLE_SIZE
            history["seed"] = TUNING_SEED
            history["run_seconds"] = elapsed

            results.append(history)

            # Release memory before starting the next run.
            del model, tokenizer
            gc.collect()

    # Combine and save every tuning result.
    results = pd.concat(results, ignore_index=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        REPORTS_DIR / "tuning_results.csv",
        index=False,
    )

    # Rank settings using validation accuracy.
    # Prefer fewer epochs when validation accuracy is tied.
    ranked = results.sort_values(
        ["val_accuracy", "epoch", "learning_rate"],
        ascending=[False, True, True],
    )

    best_settings = ranked.groupby(
        "variant",
        sort=False,
    ).head(1)

    # Display the validation results for every epoch.
    print("\n" + "=" * 60)
    print("ALL TUNING RESULTS")
    print("=" * 60)

    print(results.round(6).to_string(index=False))

    # Display the best settings for each model variant.
    print("\n" + "=" * 60)
    print("BEST VALIDATION SETTINGS")
    print("=" * 60)

    print(
        best_settings[
            [
                "variant",
                "learning_rate",
                "epoch",
                "val_accuracy",
            ]
        ].to_string(index=False)
    )

    print("\nResults saved to reports/tuning_results.csv")
    print("SUCCESS: Validation-based tuning completed!")


# Run the tuning experiment when executed directly.
if __name__ == "__main__":
    main()
