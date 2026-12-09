# Results: bilstm

Test set: 4,959 held-out reviews, never used for training, tuning or early stopping.

| Metric | Test | Validation |
|---|---|---|
| Accuracy | **0.9113** | 0.9139 |
| Precision | 0.8945 | |
| Recall | 0.9333 | |
| F1 | 0.9135 | |
| ROC-AUC | 0.9723 | 0.9712 |

## Confusion matrix (test, threshold 0.5)

| | predicted negative | predicted positive |
|---|---|---|
| **actual negative** | 2196 | 274 |
| **actual positive** | 166 | 2323 |

```
              precision    recall  f1-score   support

    negative     0.9297    0.8891    0.9089      2470
    positive     0.8945    0.9333    0.9135      2489

    accuracy                         0.9113      4959
   macro avg     0.9121    0.9112    0.9112      4959
weighted avg     0.9120    0.9113    0.9112      4959
```

## Training

- Embeddings: word2vec-google-news-300 (mode `w2v`), vocabulary coverage 90.6%
- Parameters: 12,101,889 total, 12,101,889 trainable at the end of training
- Epochs run (incl. fine-tuning, after early stopping): 7
- Training time: 11.0 min on 2 CPU cores; inference 1.039 ms / review
- Per-epoch log: [`history.csv`](history.csv) · curves: [`training_curves.png`](training_curves.png)

![training curves](training_curves.png)

## Hyper-parameter search

- Method: Bayesian optimisation (Keras Tuner), 8 trials, 2 epochs each on a 8,000-review training subset (embeddings frozen)
- Best validation accuracy during search: **0.8705**
- Search time: 12.7 min (CPU)
- All trials: [`tuning_results.csv`](tuning_results.csv)

### Selected hyper-parameters

| Hyper-parameter | Value |
|---|---|
| `spatial_dropout` | 0.1 |
| `dropout` | 0.2 |
| `dense_units` | 128 |
| `l2` | 0.0001 |
| `lr` | 0.002437 |
| `weight_decay` | 0.0001 |
| `rnn_units` | 32 |
| `rnn_layers` | 1 |
