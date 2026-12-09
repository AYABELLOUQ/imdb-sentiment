# Results: transformer

Test set: 4,959 held-out reviews, never used for training, tuning or early stopping.

| Metric | Test | Validation |
|---|---|---|
| Accuracy | **0.8853** | 0.8943 |
| Precision | 0.8987 | |
| Recall | 0.8694 | |
| F1 | 0.8838 | |
| ROC-AUC | 0.9560 | 0.9595 |

## Confusion matrix (test, threshold 0.5)

| | predicted negative | predicted positive |
|---|---|---|
| **actual negative** | 2226 | 244 |
| **actual positive** | 325 | 2164 |

```
              precision    recall  f1-score   support

    negative     0.8726    0.9012    0.8867      2470
    positive     0.8987    0.8694    0.8838      2489

    accuracy                         0.8853      4959
   macro avg     0.8856    0.8853    0.8852      4959
weighted avg     0.8857    0.8853    0.8852      4959
```

## Training

- Embeddings: word2vec-google-news-300 (mode `w2v`), vocabulary coverage 90.6%
- Parameters: 12,358,657 total, 12,358,657 trainable at the end of training
- Epochs run (incl. fine-tuning, after early stopping): 7
- Training time: 56.4 min on 2 CPU cores; inference 4.136 ms / review
- Per-epoch log: [`history.csv`](history.csv) · curves: [`training_curves.png`](training_curves.png)

![training curves](training_curves.png)

## Hyper-parameter search

- Method: Bayesian optimisation (Keras Tuner), 8 trials, 2 epochs each on a 8,000-review training subset (embeddings frozen)
- Best validation accuracy during search: **0.8633**
- Search time: 23.3 min (CPU)
- All trials: [`tuning_results.csv`](tuning_results.csv)

### Selected hyper-parameters

| Hyper-parameter | Value |
|---|---|
| `spatial_dropout` | 0.1 |
| `dropout` | 0.3 |
| `dense_units` | 64 |
| `l2` | 0 |
| `lr` | 0.001144 |
| `weight_decay` | 0.0001 |
| `d_model` | 128 |
| `num_heads` | 4 |
| `num_blocks` | 2 |
| `ff_dim` | 256 |
| `attn_dropout` | 0 |
