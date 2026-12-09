# Results: bigru

Test set: 4,959 held-out reviews, never used for training, tuning or early stopping.

| Metric | Test | Validation |
|---|---|---|
| Accuracy | **0.9232** | 0.9223 |
| Precision | 0.9247 | |
| Recall | 0.9221 | |
| F1 | 0.9234 | |
| ROC-AUC | 0.9771 | 0.9750 |

## Confusion matrix (test, threshold 0.5)

| | predicted negative | predicted positive |
|---|---|---|
| **actual negative** | 2283 | 187 |
| **actual positive** | 194 | 2295 |

```
              precision    recall  f1-score   support

    negative     0.9217    0.9243    0.9230      2470
    positive     0.9247    0.9221    0.9234      2489

    accuracy                         0.9232      4959
   macro avg     0.9232    0.9232    0.9232      4959
weighted avg     0.9232    0.9232    0.9232      4959
```

## Training

- Embeddings: word2vec-google-news-300 (mode `w2v`), vocabulary coverage 90.6%
- Parameters: 12,396,033 total, 12,396,033 trainable at the end of training
- Epochs run (incl. fine-tuning, after early stopping): 7
- Training time: 30.0 min on 2 CPU cores; inference 4.137 ms / review
- Per-epoch log: [`history.csv`](history.csv) · curves: [`training_curves.png`](training_curves.png)

![training curves](training_curves.png)

## Hyper-parameter search

- Method: Bayesian optimisation (Keras Tuner), 8 trials, 2 epochs each on a 8,000-review training subset (embeddings frozen)
- Best validation accuracy during search: **0.8699**
- Search time: 11.9 min (CPU)
- All trials: [`tuning_results.csv`](tuning_results.csv)

### Selected hyper-parameters

| Hyper-parameter | Value |
|---|---|
| `spatial_dropout` | 0.2 |
| `dropout` | 0.2 |
| `dense_units` | 128 |
| `l2` | 1e-05 |
| `lr` | 0.002459 |
| `weight_decay` | 0.0001 |
| `rnn_units` | 128 |
| `rnn_layers` | 1 |
