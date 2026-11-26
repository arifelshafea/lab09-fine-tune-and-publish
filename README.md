# Lakeshore Ticket Sorter: fine-tuning against a baseline

Model: [Lakeshore Ticket Sorter Model](https://huggingface.co/ariffatah/lakeshore-ticket-sorter-model)

Space: none, fallback used

Free ZeroGPU hosting requires an account at least 30 days old, and CPU Basic hosting requires a paid subscription.

[Watch the application demonstration](reports/demo.mp4)

## What it does

Lakeshore Ticket Sorter classifies English bike-sharing support
messages into four queues:

- billing
- bike_fault
- station
- account

The project investigates whether fine-tuning a pretrained DistilBERT
model improves classification performance compared with simpler
machine learning baselines when only a small number of labelled
training examples are available.

The Gradio application returns probability scores for all four queues.

## How to run it

### Create the environment

Install Miniconda or Anaconda, then run:

```bash
conda env create -f environment.yml
conda activate lab09-fine-tune-and-publish
```

The project uses Python 3.12 and pinned package versions.

### Reproduce the experiments

From the repository root, run:

```bash
python run_experiments.py
```

This command reproduces:

1. Validation-based hyperparameter tuning.
2. All 36 validation experiment runs.
3. Training loss and validation accuracy for every epoch.
4. Mean validation accuracy and ranges across three seeds.
5. The validation learning curve.
6. Final held-out test and separate-message evaluation.
7. The final confusion matrix.
8. The saved model, tokenizer and model card.

The generated numerical reports and plots are saved in `reports/`.
The trained model is saved in `model/`.

The first execution requires an internet connection to download
the pretrained DistilBERT model. Training runs on the CPU, and
execution time depends on the available hardware.

Runtime measurements may vary between computers.

### Run the application using the published model

The instructor approved the local Hub-based demonstration as an
alternative to deploying a Hugging Face Space.

On macOS or Linux, run:

```bash
MODEL=ariffatah/lakeshore-ticket-sorter-model python app.py
```

On Windows PowerShell, run:

```powershell
$env:MODEL = "ariffatah/lakeshore-ticket-sorter-model"
python app.py
```

Open the local URL displayed in the terminal, normally:

http://127.0.0.1:7860

The application downloads the published model from Hugging Face.
Local model weights are not required for this option.

Enter a support message and click Submit. The application displays
the predicted queue and scores for all four queues.

An empty or whitespace-only message displays:

Please enter a support message.

The application also displays the model source.

### Run the locally saved model

After reproducing the experiments, run:

```bash
python app.py
```

Ensure the MODEL environment variable is unset when using this
option.

### Run the tests

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

## Data and split

The original, unchanged `tickets_data.py` generator creates 1,200
synthetic support messages using its default arguments.

### Label distribution

| Queue | Messages |
|---|---:|
| billing | 277 |
| bike_fault | 347 |
| station | 331 |
| account | 245 |
| Total | 1,200 |

Data exploration identified no missing values and 205 repeated
text entries beyond their first occurrences.

### Fixed stratified split

| Dataset | Rows | Percentage |
|---|---:|---:|
| Training pool | 720 | 60% |
| Validation | 240 | 20% |
| Test | 240 | 20% |

The split seed is 42.

The three partitions do not overlap by ticket ID. Repeated text
patterns may occur across partitions.

Training samples of 50, 100 and 300 examples are drawn only
from the training pool using stratified sampling.

All four methods use identical sampled training rows for each
sample size and seed, and identical validation rows.

Sample fingerprints are recorded to verify fair comparisons.

The held-out test set is reserved for final evaluation and is
not used to select the model or its hyperparameters.

## Methods

### Baselines

- Most common label: a DummyClassifier using the most frequent
  training label.
- TF-IDF with logistic regression: a traditional text classification
  pipeline using unigram TF-IDF features.

Both baselines are fitted only on the sampled training rows.

### DistilBERT

The pretrained model is:

`distilbert/distilbert-base-uncased`

Two training strategies are compared:

- Head-only: freeze the pretrained body and train the classification
  head.
- Full fine-tuning: train both the pretrained body and the
  classification head.

### Hyperparameter selection

Learning rates and epoch counts were compared using a
100-example training sample and seed 42.

| Variant | Learning rates examined | Selected rate | Selected epochs |
|---|---|---:|---:|
| Head-only | 0.001, 0.0005 | 0.001 | 4 |
| Full | 0.00005, 0.00002 | 0.00005 | 4 |

Each tuning run examined five epochs. The selected settings
were determined using validation accuracy only.

Tuning was limited to one training size and one seed to
control computational cost.

### Training settings

| Setting | Value |
|---|---|
| Training sample sizes | 50, 100, 300 |
| Experiment seeds | 42, 123, 2026 |
| Batch size | 8 |
| Maximum token length | 64 |
| Optimizer | AdamW |
| Epochs | 4 |
| Device | CPU |
| Padding | Dynamic batch padding |

The seeds control sample selection, model initialization
and training batch shuffling.

## Results

### Validation accuracy across three seeds

The following table reports mean validation accuracy and the
minimum-to-maximum range across the three experiment seeds.

| Method | Training examples | Mean accuracy | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Majority | 50 | 28.75% | 28.75% | 28.75% |
| TF-IDF | 50 | 67.64% | 66.67% | 69.17% |
| Head-only | 50 | 64.31% | 59.17% | 67.08% |
| Full fine-tuning | 50 | 77.22% | 74.58% | 79.17% |
| Majority | 100 | 28.75% | 28.75% | 28.75% |
| TF-IDF | 100 | 77.78% | 75.00% | 81.67% |
| Head-only | 100 | 74.72% | 71.67% | 77.92% |
| Full fine-tuning | 100 | 86.11% | 81.67% | 89.17% |
| Majority | 300 | 28.75% | 28.75% | 28.75% |
| TF-IDF | 300 | 86.11% | 85.83% | 86.25% |
| Head-only | 300 | 78.75% | 76.25% | 81.67% |
| Full fine-tuning | 300 | 91.25% | 90.42% | 92.08% |

Full fine-tuning achieved the highest mean validation accuracy
at every training size.

Head-only training did not outperform TF-IDF on mean validation
accuracy at any of the three sizes.

### Learning curve

![Validation learning curve](reports/learning_curve.png)

The shaded regions show the minimum and maximum accuracy
across the three seeds.

### Final model selection

The final configuration was selected using validation results
before evaluating the held-out test data.

| Setting | Selected value |
|---|---|
| Method | Full DistilBERT fine-tuning |
| Training examples | 300 |
| Training seed | 42 |
| Learning rate | 0.00005 |
| Epochs | 4 |
| Validation accuracy | 91.25% |
| Validation macro F1 | 0.9148 |

Seed 42 was used as the fixed reference seed rather than
selecting a seed based on test performance.

The final evaluation reproduced the recorded validation
metrics before scoring the reserved datasets.

### Final held-out test results

All three methods were trained on the same 300 examples
and evaluated on the same 240 test messages.

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Majority | 29.17% | 0.1129 |
| TF-IDF | 82.92% | 0.8286 |
| Full fine-tuning | 90.00% | 0.9014 |

Full fine-tuning improved test accuracy over TF-IDF by
7.08 percentage points.

### Confusion matrix

![Final test confusion matrix](reports/confusion_matrix.png)

The selected model correctly classified 216 of 240 test
messages and incorrectly classified 24.

### Experiment files

- [All experiment runs](reports/results.csv)
- [Epoch training history](reports/epoch_history.csv)
- [Validation summary](reports/summary.csv)
- [Learning curve](reports/learning_curve.png)
- [Final evaluation results](reports/final.json)
- [Test confusion matrix](reports/confusion_matrix.png)
- [Written findings](REPORT.md)

## Your own 40 messages

The separate evaluation dataset is saved in
`data/own_messages.csv`.

It contains 40 messages, with ten messages for each queue.
The messages were prepared with AI drafting assistance
and are separate from the supplied generator.

They were reserved for final evaluation and were not used
for training or hyperparameter selection.

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Majority | 25.00% | 0.1000 |
| TF-IDF | 70.00% | 0.7031 |
| Full fine-tuning | 77.50% | 0.7745 |

Full fine-tuning correctly classified 31 of the 40 messages.

Compared with the generated test set, accuracy decreased
by 12.50 percentage points for full fine-tuning and
12.92 percentage points for TF-IDF.

This suggests that the generated dataset may overestimate
performance on unfamiliar messages.

## Publishing

The fine-tuned model and its model card are publicly
available on Hugging Face:

https://huggingface.co/ariffatah/lakeshore-ticket-sorter-model

The model repository includes the saved weights, tokenizer,
configuration, model card and Apache 2.0 licence.

Model weights are excluded from GitHub through `.gitignore`.
They can be recreated by running `python run_experiments.py`.

### Approved deployment fallback

Space: none, fallback used

CPU Basic hosting requires a paid subscription, and the
Hugging Face account does not yet meet the 30-day minimum
age requirement for free ZeroGPU hosting.

The instructor approved a Hub-based local application and
recorded demonstration as an alternative.

Run the application using:

```bash
MODEL=ariffatah/lakeshore-ticket-sorter-model python app.py
```

The demonstration is available at:

[Application demonstration video](reports/demo.mp4)

The 70-second recording shows the application using the
published model, examples for all four queues, probability
scores and the empty-input message.

The original recording was slowed down for readability
and converted to MP4. Its predictions and demonstration
content were not altered.

The original Space deployment files and publishing script
are retained in the repository. A Space has not been
deployed.

Hugging Face authentication credentials are not stored
in the project files.

## Tests

The automated tests cover:

- Stratified split sizes and non-overlapping ticket IDs.
- Training sample size, label coverage and membership.
- Baseline performance and training-only fitting.
- Tokenization and truncation.
- Head-only freezing and unchanged body weights.
- Full fine-tuning and changed body weights.
- Seed reproducibility.
- Memorization of a small training batch.
- Evaluation metrics and plots.
- Experiment completeness and shared sample fingerprints.
- Model saving and prediction equivalence after reloading.
- Required model card headings and results.
- Four application scores that sum to one.
- Empty and whitespace-only input.
- Hugging Face model-loading logic.

Run all quality checks with:

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

## Limitations

- The training dataset contains invented support messages,
  not actual customer records.
- Repeated sentence patterns may make classification easier.
- Some vague messages have labels that cannot be inferred
  reliably from their text alone.
- Mixed-topic messages can be difficult to classify.
- The separate evaluation dataset is small and was prepared
  with AI drafting assistance.
- Hyperparameter tuning was limited to one sample size
  and seed.
- Full fine-tuning requires more computational resources
  than TF-IDF.
- The model was evaluated on English messages only.
- Probability scores are not calibrated confidence estimates.
- Real-world customer support performance has not been
  established.

Human review and evaluation on actual customer messages
are recommended before operational deployment.

**AI Use Declaration**

ChatGPT was used to assist with identifying and correcting
coding errors, clarifying technical concepts, and improving
the clarity of written explanations. I reviewed the code,
executed the experiments, verified the results, and take
responsibility for the final submission.