"""Run fair baseline and DistilBERT classification experiments."""

import argparse
import gc
import hashlib
import time
from pathlib import Path

import pandas as pd

from baselines import (
    build_majority_baseline,
    build_tfidf_baseline,
)
from evaluate import (
    calculate_metrics,
    plot_learning_curve,
    summarize_results,
)
from finetune import (
    BATCH_SIZE,
    EPOCHS,
    FULL_LEARNING_RATE,
    HEAD_LEARNING_RATE,
    create_dataloader,
    predict_labels,
    train_model,
)
from prepare import (
    EXPERIMENT_SEEDS,
    SAMPLE_SIZES,
    sample_training_data,
    split_data,
)

# Define the report directory and output files.
REPORTS_DIR = Path("reports")
RESULTS_PATH = REPORTS_DIR / "results.csv"
HISTORY_PATH = REPORTS_DIR / "epoch_history.csv"
SUMMARY_PATH = REPORTS_DIR / "summary.csv"
CURVE_PATH = REPORTS_DIR / "learning_curve.png"

# Define the selected validation-based learning rates.
LEARNING_RATES = {
    "head_only": HEAD_LEARNING_RATE,
    "full": FULL_LEARNING_RATE,
}

METHODS = ("majority", "tfidf", "head_only", "full")


# Create a fingerprint identifying the exact sampled training rows.
def sample_fingerprint(sample: pd.DataFrame) -> str:
    ticket_ids = sorted(sample["ticket_id"].tolist())

    text = ",".join(str(ticket_id) for ticket_id in ticket_ids)

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Save a CSV through a temporary file to reduce corruption risk.
def save_csv(data: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    data.to_csv(temporary_path, index=False)

    temporary_path.replace(path)


# Save completed experiment results and epoch histories.
def save_progress(results: list, histories: list) -> None:
    save_csv(pd.DataFrame(results), RESULTS_PATH)

    if histories:
        history_table = pd.concat(
            histories,
            ignore_index=True,
        )

        save_csv(history_table, HISTORY_PATH)


# Record the results of one completed experiment.
def record_result(
    results: list,
    method: str,
    size: int,
    seed: int,
    fingerprint: str,
    metrics: dict,
    elapsed: float,
    learning_rate: float = 0.0,
    epochs: int = 0,
) -> None:
    results.append(
        {
            "method": method,
            "sample_size": size,
            "seed": seed,
            "sample_fingerprint": fingerprint,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "run_seconds": elapsed,
        }
    )

    print(
        f"Method: {method} | "
        f"Size: {size} | "
        f"Seed: {seed} | "
        f"Accuracy: {metrics['accuracy']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f} | "
        f"Seconds: {elapsed:.2f}",
        flush=True,
    )


# Verify that the completed experiment grid is fair and complete.
def validate_results(results: pd.DataFrame) -> None:
    expected_runs = len(METHODS) * len(SAMPLE_SIZES) * len(EXPERIMENT_SEEDS)

    # Check the total number of runs.
    if len(results) != expected_runs:
        raise ValueError(f"Expected {expected_runs} runs, got {len(results)}.")

    # Check for repeated experiment combinations.
    if results.duplicated(subset=["method", "sample_size", "seed"]).any():
        raise ValueError("Duplicate experiment combinations found.")

    # Verify fairness for every sample size and seed.
    for _, group in results.groupby(["sample_size", "seed"]):
        if set(group["method"]) != set(METHODS):
            raise ValueError("Missing experiment methods.")

        if group["sample_fingerprint"].nunique() != 1:
            raise ValueError("Methods used different training samples.")

    # Verify all metric values are within valid ranges.
    for column in ["val_accuracy", "val_macro_f1"]:
        if not results[column].between(0, 1).all():
            raise ValueError(f"Invalid values found in {column}.")


# Run the full validation experiment grid.
def run_validation_experiments():
    start_time = time.perf_counter()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Create the fixed split before fitting any model.
    train, validation, _ = split_data()

    results = []
    histories = []

    # Start a fresh experiment rather than reuse old results.
    RESULTS_PATH.unlink(missing_ok=True)
    HISTORY_PATH.unlink(missing_ok=True)
    SUMMARY_PATH.unlink(missing_ok=True)
    CURVE_PATH.unlink(missing_ok=True)

    print("=" * 60)
    print("LAKESHORE TICKET SORTER: EXPERIMENT GRID")
    print("=" * 60)

    print("Training pool:", len(train))
    print("Validation rows:", len(validation))
    print("Sample sizes:", SAMPLE_SIZES)
    print("Experiment seeds:", EXPERIMENT_SEEDS)

    # Evaluate every sample size and seed.
    for size in SAMPLE_SIZES:
        for seed in EXPERIMENT_SEEDS:
            print("\n" + "=" * 60)
            print(f"Training size: {size} | Seed: {seed}")
            print("=" * 60)

            # Draw one shared training sample for all four methods.
            sample = sample_training_data(train, size, seed)

            fingerprint = sample_fingerprint(sample)

            # Create both baseline models.
            baselines = {
                "majority": build_majority_baseline(),
                "tfidf": build_tfidf_baseline(seed),
            }

            # Train and evaluate each baseline separately.
            for method, model in baselines.items():
                run_start = time.perf_counter()

                # Fit using only the shared training sample.
                model.fit(sample["text"], sample["label"])

                # Evaluate on the fixed validation rows.
                predictions = model.predict(validation["text"])

                metrics = calculate_metrics(
                    validation["label"],
                    predictions,
                )

                # Record both training and evaluation time.
                elapsed = time.perf_counter() - run_start

                record_result(
                    results=results,
                    method=method,
                    size=size,
                    seed=seed,
                    fingerprint=fingerprint,
                    metrics=metrics,
                    elapsed=elapsed,
                )

                save_progress(results, histories)

            # Release baseline model memory.
            del baselines, model
            gc.collect()

            # Train and evaluate both DistilBERT variants.
            for variant, learning_rate in LEARNING_RATES.items():
                run_start = time.perf_counter()

                model, tokenizer, history = train_model(
                    train=sample,
                    validation=validation,
                    variant=variant,
                    seed=seed,
                    learning_rate=learning_rate,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                )

                # Create validation batches without shuffling.
                validation_loader = create_dataloader(
                    validation,
                    tokenizer,
                    seed=seed,
                    batch_size=BATCH_SIZE,
                    shuffle=False,
                )

                # Predict the labels of the shared validation rows.
                predictions = predict_labels(
                    model,
                    validation_loader,
                )

                metrics = calculate_metrics(
                    validation["label"],
                    predictions,
                )

                elapsed = time.perf_counter() - run_start

                # Record the completed fine-tuning experiment.
                record_result(
                    results=results,
                    method=variant,
                    size=size,
                    seed=seed,
                    fingerprint=fingerprint,
                    metrics=metrics,
                    elapsed=elapsed,
                    learning_rate=learning_rate,
                    epochs=EPOCHS,
                )

                # Preserve the metrics from every training epoch.
                history["method"] = variant
                history["sample_size"] = size
                history["seed"] = seed
                history["learning_rate"] = learning_rate
                history["sample_fingerprint"] = fingerprint

                histories.append(history)

                # Save results immediately after each completed run.
                save_progress(results, histories)

                # Release memory before starting another model.
                del model, tokenizer, validation_loader
                gc.collect()

    # Convert completed results into a DataFrame.
    results = pd.DataFrame(results)

    # Verify experiment completeness and shared training samples.
    validate_results(results)

    # Calculate mean and range across the experiment seeds.
    summary = summarize_results(results)

    save_csv(summary, SUMMARY_PATH)

    # Generate the required validation learning curve.
    plot_learning_curve(results, CURVE_PATH)

    # Display the final validation summary.
    print("\n" + "=" * 60)
    print("VALIDATION ACCURACY SUMMARY")
    print("=" * 60)

    print(summary.round(4).to_string(index=False))

    print("\nTotal experiment runs:", len(results))

    total_seconds = time.perf_counter() - start_time

    print(f"Total experiment time: {total_seconds:.2f} seconds")

    print("\nReports saved successfully:")
    print(RESULTS_PATH)
    print(HISTORY_PATH)
    print(SUMMARY_PATH)
    print(CURVE_PATH)

    print("\nSUCCESS: Complete validation experiment grid passed!")


# Coordinate the complete reproducible experiment workflow.
def main():
    parser = argparse.ArgumentParser(
        description="Run the Lakeshore Ticket Sorter experiments."
    )

    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Run only the validation experiment grid.",
    )

    args = parser.parse_args()

    # Allow the validation grid to run independently.
    if args.validation_only:
        run_validation_experiments()
        return

    # Import these functions here to avoid circular imports.
    from final_evaluation import main as run_final_evaluation
    from tune_settings import main as run_tuning

    # Stage 1: Reproduce validation-based hyperparameter tuning.
    print("\n" + "=" * 60)
    print("STAGE 1: HYPERPARAMETER TUNING")
    print("=" * 60)

    run_tuning()

    # Stage 2: Reproduce all validation experiments.
    print("\n" + "=" * 60)
    print("STAGE 2: VALIDATION EXPERIMENT GRID")
    print("=" * 60)

    run_validation_experiments()

    # Stage 3: Reproduce the fixed final evaluation.
    print("\n" + "=" * 60)
    print("STAGE 3: FINAL HELD-OUT EVALUATION")
    print("=" * 60)

    run_final_evaluation()

    # Confirm completion of the entire workflow.
    print("\n" + "=" * 60)
    print("SUCCESS: Complete reproducibility workflow finished!")
    print("=" * 60)


# Execute the experiment workflow when run directly.
if __name__ == "__main__":
    main()
