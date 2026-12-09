# BiLSTM: Bidirectional Long Short-Term Memory

Recurrent model (an RNN variant). Each LSTM cell has an input, a forget and an output gate plus a separate memory cell.
The gates let it keep information over long spans and avoid the vanishing gradients of a plain RNN.

**Test accuracy: 91.13 %** · F1 0.9135 · ROC-AUC 0.9723 → full numbers in [`results.md`](results.md) / [`results.json`](results.json)

## Architecture

```
token ids (300)                        left-padded, last 300 tokens of the review
  → Embedding 40,000 × 300             initialised with Word2Vec (Google News), frozen → fine-tuned
  → SpatialDropout1D(0.1)
  → Bidirectional(LSTM(32, return_sequences=True))      → (300, 64)
  → MaskedPooling: [mean ‖ max] over time, padding excluded → 128
  → Dense(128, ReLU, L2 = 1e-4) → Dropout(0.2)
  → Dense(1, sigmoid)                  P(positive)
```

| Part | Parameters |
|---|---|
| Embedding | 12,000,000 (frozen in phase 1, trainable in phase 2) |
| BiLSTM | 85,248 |
| Dense head | 16,641 |
| **Total** | **12,101,889** |

Design choices (shared with the BiGRU so the two recurrent cells can be compared directly):
- **Bidirectional:** each time step sees both left and right context, which matters for negation ("not bad at all").
- **Mean + max pooling over all hidden states** instead of the last hidden state only. This gives the classifier direct access to every position
  rather than relying on a single state at the end of 300 steps.
- Left padding, with padded positions excluded from the pooling by an explicit mask built from the token ids.

## Techniques applied

**Pretrained embeddings.** Word2Vec Google News vectors loaded with Gensim cover 90.6 % of the vocabulary.
Training runs in two phases:
- *Phase 1:* frozen embeddings, up to 5 epochs.
- *Phase 2:* unfrozen embeddings, fine-tuned at 0.1 × the learning rate, up to 2 epochs.

**Optimization**
- AdamW (lr 2.44e-3, weight decay 1e-4), gradient clipping `clipnorm=1.0`, batch size 128.
- `ReduceLROnPlateau` on validation loss (×0.5, patience 1). It fired once, after the dip at epoch 4.
- Early stopping on validation loss with best-weight restore. In phase 2 it kept epoch 6 (val loss 0.265) and discarded epoch 7.
- Regularization: spatial dropout 0.1, dropout 0.2, L2 1e-4 (tuned).

**Hyper-parameter tuning.** Bayesian optimization (Keras Tuner) ran 8 trials × 2 epochs on 8,000 training reviews, scored by validation accuracy.

| Hyper-parameter | Search space | Selected |
|---|---|---|
| LSTM units | 32, 64, 128 | **32** |
| LSTM layers | 1–2 | **1** |
| Spatial dropout | 0.1–0.4 | **0.1** |
| Dropout | 0.2–0.5 | **0.2** |
| Dense units | 32, 64, 128 | **128** |
| L2 | 0, 1e-5, 1e-4 | **1e-4** |
| Learning rate | 3e-4 – 3e-3 (log) | **2.44e-3** |
| Weight decay | 1e-4, 1e-3, 1e-2 | **1e-4** |

All trials are in [`tuning_results.csv`](tuning_results.csv). The tuner preferred a small single-layer LSTM, and both 2-layer configurations were among the three worst.
On only 8k reviews and 2 epochs, the smaller models converge faster, and this short search budget favours them.

## Training

![curves](training_curves.png)

Validation accuracy was still rising when phase 1 hit its 5-epoch limit (90.98 %). Fine-tuning the embeddings added another
0.4 points (91.39 %). The model was cut off by the epoch budget, not by early stopping, so a longer frozen phase
and a larger search budget (where 64–128 units can catch up) are the most likely ways to improve it.

**Comparison with the BiGRU:** the BiLSTM is 1.2 points behind on test accuracy (91.13 vs 92.32 %), but it trained in about a third
of the time (11 vs 30 min) with a quarter of the recurrent parameters. Its errors lean toward false positives (precision 0.894, recall 0.933).

## Run

```bash
python src/train.py --model lstm --trials 8 --tune_samples 8000 --tune_epochs 2 --epochs_frozen 5 --epochs_finetune 2
```
