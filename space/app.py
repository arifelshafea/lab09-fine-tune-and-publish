"""Hugging Face Space for Lakeshore Ticket Sorter."""

from functools import lru_cache

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Define the published model and inference settings.
MODEL_ID = "ariffatah/lakeshore-ticket-sorter-model"
MAX_LENGTH = 64


# Download and load the published model only once.
@lru_cache(maxsize=1)
def get_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        use_safetensors=True,
    )

    model.to("cpu")
    model.eval()

    return model, tokenizer


# Classify a support message and return all four scores.
def classify_ticket(message):
    # Handle empty input without raising an application error.
    if not isinstance(message, str) or not message.strip():
        return None, "Please enter a support message."

    model, tokenizer = get_model()

    # Tokenize the message using the original training limit.
    inputs = tokenizer(
        message.strip(),
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    # Generate predictions without updating model weights.
    with torch.no_grad():
        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1,
        )[0]

    # Use the label mapping stored with the published model.
    scores = {
        model.config.id2label[index]: float(probability)
        for index, probability in enumerate(probabilities)
    }

    return scores, "Classification completed."


# Build the public Gradio interface.
def build_app():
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
            "queues: billing, bike_fault, station or account."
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


# Launch the Hugging Face Space.
if __name__ == "__main__":
    demo = build_app()
    demo.launch()
