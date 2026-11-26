---
title: Lakeshore Ticket Sorter
emoji: 🚲
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.5.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
---

# Lakeshore Ticket Sorter

An educational AI application that classifies bike-sharing support
messages into four queues:

- billing
- bike_fault
- station
- account

## Model

The application uses a fully fine-tuned DistilBERT model.

Model repository:
https://huggingface.co/ariffatah/lakeshore-ticket-sorter-model

## Performance

The model was trained on 300 synthetic support messages.

| Evaluation dataset | Accuracy | Macro F1 |
|---|---:|---:|
| Validation | 91.25% | 0.9148 |
| Held-out test | 90.00% | 0.9014 |
| Separate 40 messages | 77.50% | 0.7745 |

## How to use

Enter a support message and click Submit. The application returns
a predicted queue and probability scores for all four queues.

## Limitations

The training data was invented and does not represent actual
customer support records. The probability scores are not
calibrated confidence estimates.

Human review is recommended before using the model in a real
customer support workflow.

Developed for AIGC 5005 - Lab 09: Fine-Tune and Publish.
