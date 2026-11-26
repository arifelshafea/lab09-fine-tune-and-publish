"""Gradio application for Lakeshore Ticket Sorter."""

import os
from functools import lru_cache

import gradio as gr
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from finetune import DEVICE, predict_probabilities
from share import load_saved_model

# Read the optional Hugging Face model repository from the environment.
MODEL = os.environ.get("MODEL", "").strip()


# Load the selected model and tokenizer only once.
@lru_cache(maxsize=1)
def get_model():
    # Load the local saved model when MODEL is not specified.
    if not MODEL:
        print("Loading model from the local model folder.")
        return load_saved_model()

    # Load the published model directly from Hugging Face.
    print(f"Loading model from Hugging Face: {MODEL}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL,
        use_safetensors=True,
    )

    model.to(DEVICE)
    model.eval()

    return model, tokenizer


# Classify a support message and return all four probability scores.
def classify_ticket(message: str):
    # Handle empty input with a friendly message instead of an exception.
    if not isinstance(message, str) or not message.strip():
        return None, "Please enter a support message."

    # Load the selected model and tokenizer.
    model, tokenizer = get_model()

    # Generate probability scores for all four support queues.
    scores = predict_probabilities(
        message.strip(),
        model,
        tokenizer,
    )

    return scores, "Classification completed."


# Build the Gradio user interface.
def build_app() -> gr.Interface:
    # Display the actual model source in the application.
    model_source = MODEL if MODEL else "Local model folder"

    return gr.Interface(
        fn=classify_ticket,
        inputs=gr.Textbox(
            label="Customer support message",
            placeholder="Enter your bike-sharing support message...",
            lines=4,
        ),
        outputs=[
            gr.Label(
                label="Predicted support queue",
                num_top_classes=4,
            ),
            gr.Textbox(
                label="Status",
                interactive=False,
            ),
        ],
        title="🚲 Lakeshore Ticket Sorter",
        description=(
            "Classify a bike-sharing support message into one of four "
            "queues: billing, bike_fault, station or account.\n\n"
            f"**Model source:** {model_source}"
        ),
        examples=[
            ["Why was I charged twice for my monthly subscription?"],
            ["The brakes on my rental bicycle are not working."],
            ["There are no empty docks at the rental station."],
            ["I forgot my password and cannot access my account."],
        ],
        cache_examples=False,
        article=(
            "Educational demonstration trained on synthetic support "
            "messages. Probability scores are not calibrated confidence "
            "estimates. Human review is recommended."
        ),
        flagging_mode="never",
    )


# Launch the application when executed directly.
if __name__ == "__main__":
    demo = build_app()
    demo.launch()
