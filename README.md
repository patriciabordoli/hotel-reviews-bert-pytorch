# Hotel review sentiment: fine-tuning a Spanish BERT in PyTorch

BETO, a Spanish BERT, fine-tuned with a hand-written PyTorch training loop to classify 13,241 Spanish accommodation reviews as negative, neutral or positive. Every run is tracked in Weights & Biases, and the best model is published on the Hugging Face Hub. This is the follow-up to [hotel-reviews-sentiment-beto](https://github.com/patriciabordoli/hotel-reviews-sentiment-beto), where a fastText classifier in R set the baseline, and it uses the same test reviews.

**Key result:** on the same 2,647 test reviews, fine-tuned BETO reaches **0.893 accuracy and κ 0.755** on three classes, against 0.829 and 0.615 for fastText. F1 on the hard neutral class rises from 0.40 to 0.56.

**Model on the Hugging Face Hub:** [patriciabordoli/beto-hotel-reviews-sentiment](https://huggingface.co/patriciabordoli/beto-hotel-reviews-sentiment)

## Why this project

The original project used BETO only to re-check the reviews fastText got wrong. Here the transformer is trained on the task itself, and the question is whether it fixes the hard case: neutral, 3-star reviews.

## What I did

- Exported the reviews from R with the original 80/20 stratified splits, so fastText and BERT are scored on exactly the same test reviews ([`scripts/export_reviews.R`](scripts/export_reviews.R)).
- Held out 10% of the training reviews for validation; the test set is used once, at the end.
- Wrote the training loop by hand instead of using `Trainer`: AdamW with weight decay, linear warm-up and decay, mixed precision (fp16), gradient clipping, early stopping on validation macro F1, and checkpoints that can be resumed.
- Logged loss, learning rate, gradient norm and validation metrics to Weights & Biases.
- Ran on a free Kaggle GPU.

## Results

Three classes, same test set (2,647 reviews: 408 negative, 346 neutral, 1,893 positive):

| Metric | fastText (R project) | BETO fine-tuned |
| --- | --- | --- |
| Accuracy | 0.829 | **0.893** |
| Cohen's kappa | 0.615 | **0.755** |
| Macro F1 | 0.688 | **0.788** |
| F1, negative | 0.740 | **0.853** |
| F1, neutral | 0.402 | **0.555** |
| F1, positive | 0.921 | **0.957** |
| Recall, neutral | 0.376 | **0.503** |

![Confusion matrix of fine-tuned BETO on the test set](figures/confusion-3class.png)

Training (4 epochs, about 1.7 minutes each on a Kaggle T4 GPU):

| Epoch | Train loss | Validation loss | Validation accuracy | Validation macro F1 |
| --- | --- | --- | --- | --- |
| 1 | 0.427 | 0.330 | 0.870 | 0.760 |
| 2 | 0.232 | **0.317** | 0.875 | 0.755 |
| 3 | 0.149 | 0.385 | 0.872 | 0.765 |
| 4 | 0.088 | 0.449 | 0.875 | **0.771** |

- BETO improves every class, and most of all the neutral one, but neutral reviews are still the weak spot: half of them are classified as negative or positive.
- Almost every error involves the neutral class: only 4 of 2,647 reviews are flipped between negative and positive. Misread neutral reviews lean positive (105) more than negative (67).
- Validation loss is lowest after epoch 2 and rises afterwards while macro F1 keeps creeping up: the model becomes over-confident on the reviews it gets wrong, even as it gets slightly more of them right. The checkpoint was selected on macro F1 (epoch 4). Selecting on loss, or adding label smoothing, are the next runs to try.
- Early stopping never triggered: macro F1 improved in the last epoch, so a fifth epoch might help a little.

## Next runs

- Class-weighted loss or label smoothing for the neutral class.
- A sweep over learning rate and sequence length in Weights & Biases.
- The binary task (`TASK = "binary"`), against fastText's 0.958 accuracy.

## Stack

Python · PyTorch · Hugging Face Transformers and Hub · Weights & Biases · scikit-learn · Kaggle Notebooks · R (data export)

## Reproduce

1. Run `scripts/export_reviews.R` in the original project to create `reviews_splits.csv`.
2. Upload the CSV to Kaggle as a private dataset and attach it to the notebook.
3. Add two Kaggle secrets: `WANDB_API_KEY` and `HF_TOKEN`.
4. Turn on a GPU and internet, and run [`notebooks/bert-hotel-reviews.ipynb`](notebooks/bert-hotel-reviews.ipynb). Set `TASK = "binary"` for the two-class version.

## Repository layout

```
notebooks/  Kaggle notebook, saved with its outputs
scripts/    R script that exports the reviews and splits
figures/    figures used in this README
data/       data description only
```

---
More work at [github.com/patriciabordoli](https://github.com/patriciabordoli)
