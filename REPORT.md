# Lakeshore Ticket Sorter — Experimental Findings

## Main result

At 300 training examples, the best baseline, TF-IDF with logistic regression, achieved a mean validation accuracy of 86.11%, while full DistilBERT fine-tuning achieved 91.25%; on the held-out test set, their accuracies were 82.92% and 90.00%, respectively.

## Where fine-tuning helped

The learning curve in `reports/learning_curve.png` shows that full fine-tuning outperformed TF-IDF at every training size. At 50, 100 and 300 examples, full fine-tuning achieved mean validation accuracies of 77.22%, 86.11% and 91.25%, compared with 67.64%, 77.78% and 86.11% for TF-IDF.

However, head-only training performed worse than TF-IDF at all three sizes. At 300 examples, its mean accuracy was 78.75%. Full fine-tuning also required considerably more computation, averaging 213.12 seconds per run at 300 examples, compared with 0.04 seconds for TF-IDF.

## Possible reasons

One possible reason is that the generated messages repeat sentence patterns, which makes TF-IDF a strong baseline. Data exploration identified 205 repeated text entries beyond their first occurrences.

Another possible reason is that freezing the pretrained model limits its ability to adapt to this particular classification task. I checked this by comparing head-only training with full fine-tuning using identical training samples and validation rows.

Seed variation was also examined. At 300 examples, full fine-tuning ranged from 90.42% to 92.08%, while TF-IDF ranged from 85.83% to 86.25%. These ranges did not overlap, although this does not establish statistical significance.

## Separate evaluation messages

On the 40 separate messages prepared with AI drafting assistance, full fine-tuning achieved 77.50% accuracy, compared with 70.00% for TF-IDF. Both methods performed worse than on the generated test set. This suggests that the generated dataset may overestimate performance on unfamiliar messages.

## Recommendation

I recommend full fine-tuning as a candidate for suggesting support queues, with human review before routing decisions. It provides better classification accuracy but requires more training resources. I would reconsider this recommendation if evaluation on actual customer messages showed little improvement over TF-IDF.

## Limitations

The training data is synthetic, and the separate evaluation set contains only 40 messages. Some generated messages contain vague or mixed topics that are difficult to classify reliably. The results do not establish real-world performance, operational cost savings or reliable confidence calibration.