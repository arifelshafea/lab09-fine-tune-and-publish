"""Build and train the two baseline ticket classification models."""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# Build the most common label baseline.
def build_majority_baseline() -> DummyClassifier:
    return DummyClassifier(strategy="most_frequent")


# Build the TF-IDF and Logistic Regression baseline.
def build_tfidf_baseline(seed: int) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 1),
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )


# Train both baselines using exactly the same training rows.
def train_baselines(
    train: pd.DataFrame,
    seed: int,
) -> dict[str, DummyClassifier | Pipeline]:
    # Use only message text as the input feature.
    texts = train["text"]
    labels = train["label"]

    # Create the two baseline models.
    models = {
        "majority": build_majority_baseline(),
        "tfidf": build_tfidf_baseline(seed),
    }

    # Fit both models exclusively on the supplied training sample.
    for model in models.values():
        model.fit(texts, labels)

    return models
