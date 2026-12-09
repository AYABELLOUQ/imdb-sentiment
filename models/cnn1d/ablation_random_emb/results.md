# Results: cnn1d

Test set: 4,959 held-out reviews, never used for training, tuning or early stopping.

| Metric | Test | Validation |
|---|---|---|
| Accuracy | **0.9020** | 0.9074 |
| Precision | 0.9274 | |
| Recall | 0.8730 | |
| F1 | 0.8994 | |
| ROC-AUC | 0.9677 | 0.9684 |

## Confusion matrix (test, threshold 0.5)

| | predicted negative | predicted positive |
|---|---|---|
| **actual negative** | 2300 | 170 |
| **actual positive** | 316 | 2173 |

```
              precision    recall  f1-score   support

    negative     0.8792    0.9312    0.9044      2470
    positive     0.9274    0.8730    0.8994      2489

    accuracy                         0.9020      4959
   macro avg     0.9033    0.9021    0.9019      4959
weighted avg     0.9034    0.9020    0.9019      4959
```

## Training

- Embeddings: random init (trainable) (mode `random`), vocabulary coverage 90.6%
- Parameters: 12,487,041 total, 12,486,273 trainable at the end of training
- Epochs run (incl. fine-tuning, after early stopping): 5
- Training time: 17.2 min on 2 CPU cores; inference 1.071 ms / review
- Per-epoch log: [`history.csv`](history.csv) · curves: [`training_curves.png`](training_curves.png)

![training curves](training_curves.png)

## Hyper-parameter search

- Not tuned in this run: the hyper-parameters below were reused (see the README).

### Selected hyper-parameters

| Hyper-parameter | Value |
|---|---|
| `spatial_dropout` | 0.3 |
| `dropout` | 0.2 |
| `dense_units` | 64 |
| `l2` | 0 |
| `lr` | 0.002319 |
| `weight_decay` | 0.001 |
| `filters` | 128 |
| `kernel_sizes` | [3, 4, 5] |
| `conv_layers` | 1 |
