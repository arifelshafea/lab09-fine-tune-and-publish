"""Evaluate ticket classifiers and create experimental plots."""

from pathlib import Path

import matplotlib

# Use a non-interactive backend for reproducible plot generation.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)

from tickets_data import LABELS

# Define readable names for the four experiment methods.
METHOD_NAMES = {
    "majority": "Most common label",
    "tfidf": "TF-IDF + Logistic Regression",
    "head_only": "DistilBERT head-only",
    "full": "DistilBERT full fine-tuning",
}


# Calculate the two required classification metrics.
def calculate_metrics(
    actual_labels,
    predicted_labels,
) -> dict[str, float]:
    return {
        "accuracy": float(
            accuracy_score(
                actual_labels,
                predicted_labels,
            )
        ),
        "macro_f1": float(
            f1_score(
                actual_labels,
                predicted_labels,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
    }


# Summarize validation accuracy across the experiment seeds.
def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    summary = results.groupby(
        ["method", "sample_size"],
        as_index=False,
    )["val_accuracy"].agg(
        mean="mean",
        minimum="min",
        maximum="max",
        runs="count",
    )

    return summary


# Create a learning curve showing mean accuracy and seed ranges.
def plot_learning_curve(
    results: pd.DataFrame,
    output_path: str | Path,
) -> None:
    summary = summarize_results(results)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot each method separately.
    for method, display_name in METHOD_NAMES.items():
        method_results = summary[summary["method"] == method].sort_values("sample_size")

        if method_results.empty:
            continue

        sizes = method_results["sample_size"].to_numpy()
        means = method_results["mean"].to_numpy()
        minimums = method_results["minimum"].to_numpy()
        maximums = method_results["maximum"].to_numpy()

        # Draw the mean validation accuracy.
        line = ax.plot(
            sizes,
            means,
            marker="o",
            linewidth=2,
            label=display_name,
        )[0]

        # Show the minimum and maximum accuracy across seeds.
        ax.fill_between(
            sizes,
            minimums,
            maximums,
            color=line.get_color(),
            alpha=0.15,
        )

    # Add labels, title and legend.
    ax.set_title("Lakeshore Ticket Sorter: Validation Learning Curve")
    ax.set_xlabel("Number of training examples")
    ax.set_ylabel("Validation accuracy")
    ax.set_ylim(0, 1.0)

    ax.set_xticks(sorted(results["sample_size"].unique()))

    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    # Explain the meaning of the shaded ranges.
    fig.text(
        0.5,
        0.01,
        "Lines show means; shaded areas show min-max ranges across seeds.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 1))

    # Save the plot to the requested location.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)


# Create and save a confusion matrix for the final evaluation.
def plot_confusion_matrix(
    actual_labels,
    predicted_labels,
    output_path: str | Path,
    title: str = "Final Model: Test Confusion Matrix",
) -> None:
    # Use a fixed label order for consistent comparisons.
    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=LABELS,
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=LABELS,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    ax.set_title(title)
    ax.set_xlabel("Predicted queue")
    ax.set_ylabel("Actual queue")

    fig.tight_layout()

    # Save the confusion matrix.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)
