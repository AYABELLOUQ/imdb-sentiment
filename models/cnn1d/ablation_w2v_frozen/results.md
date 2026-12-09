# Results: cnn1d

Test set: 4,959 held-out reviews, never used for training, tuning or early stopping.

| Metric | Test | Validation |
|---|---|---|
| Accuracy | **0.9046** | 0.9109 |
| Precision | 0.8865 | |
| Recall | 0.9289 | |
| F1 | 0.9072 | |
| ROC-AUC | 0.9683 | 0.9702 |

## Confusion matrix (test, threshold 0.5)

| | predicted negative | predicted positive |
|---|---|---|
| **actual negative** | 2174 | 296 |
| **actual positive** | 177 | 2312 |

```
              precision    recall  f1-score   support

    negative     0.9247    0.8802    0.9019      2470
    positive     0.8865    0.9289    0.9072      2489

    accuracy                         0.9046      4959
   macro avg     0.9056    0.9045    0.9045      4959
weighted avg     0.9055    0.9046    0.9046      4959
```

## Training

- Embeddings: word2vec-google-news-300 (mode `w2v_frozen`), vocabulary coverage 90.6%
- Parameters: 12,487,041 total, 486,273 trainable at the end of training
- Epochs run (incl. fine-tuning, after early stopping): 7
- Training time: 17.3 min on 2 CPU cores; inference 1.038 ms / review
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
