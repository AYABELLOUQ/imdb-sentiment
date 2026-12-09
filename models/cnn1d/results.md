# Results: cnn1d

Test set: 4,959 held-out reviews, never used for training, tuning or early stopping.

| Metric | Test | Validation |
|---|---|---|
| Accuracy | **0.9129** | 0.9173 |
| Precision | 0.9142 | |
| Recall | 0.9120 | |
| F1 | 0.9131 | |
| ROC-AUC | 0.9724 | 0.9727 |

## Confusion matrix (test, threshold 0.5)

| | predicted negative | predicted positive |
|---|---|---|
| **actual negative** | 2257 | 213 |
| **actual positive** | 219 | 2270 |

```
              precision    recall  f1-score   support

    negative     0.9116    0.9138    0.9127      2470
    positive     0.9142    0.9120    0.9131      2489

    accuracy                         0.9129      4959
   macro avg     0.9129    0.9129    0.9129      4959
weighted avg     0.9129    0.9129    0.9129      4959
```

## Training

- Embeddings: word2vec-google-news-300 (mode `w2v`), vocabulary coverage 90.6%
- Parameters: 12,487,041 total, 12,486,273 trainable at the end of training
- Epochs run (incl. fine-tuning, after early stopping): 7
- Training time: 19.2 min on 2 CPU cores; inference 2.071 ms / review
- Per-epoch log: [`history.csv`](history.csv) · curves: [`training_curves.png`](training_curves.png)

![training curves](training_curves.png)

## Hyper-parameter search

- Method: Bayesian optimisation (Keras Tuner), 8 trials, 2 epochs each on a 8,000-review training subset (embeddings frozen)
- Best validation accuracy during search: **0.8471**
- Search time: 15.6 min (CPU)
- All trials: [`tuning_results.csv`](tuning_results.csv)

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
