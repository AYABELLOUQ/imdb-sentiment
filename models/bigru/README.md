# BiGRU: Bidirectional Gated Recurrent Unit

Recurrent model (an RNN variant). The GRU has two gates (update, reset) instead of the LSTM's three,
so it has ~25 % fewer recurrent parameters and trains faster, usually with similar accuracy.

**Test accuracy: 92.32 %** · F1 0.9234 · ROC-AUC 0.9771 → full numbers in [`results.md`](results.md) / [`results.json`](results.json)

## Architecture

```
token ids (300)                        left-padded, last 300 tokens of the review
  → Embedding 40,000 × 300             initialised with Word2Vec (Google News), frozen → fine-tuned
  → SpatialDropout1D(0.2)              drops whole embedding channels
  → Bidirectional(GRU(128, return_sequences=True))      → (300, 256)
  → MaskedPooling: [mean ‖ max] over time, padding excluded → 512
  → Dense(128, ReLU, L2 = 1e-5) → Dropout(0.2)
  → Dense(1, sigmoid)                  P(positive)
```

| Part | Parameters |
|---|---|
| Embedding | 12,000,000 (frozen in phase 1, trainable in phase 2) |
| BiGRU | 330,240 |
| Dense head | 65,793 |
| **Total** | **12,396,033** |

Design choices:
- **Bidirectional:** a review is read both forwards and backwards, so every position sees its full context ("not … good").
- **Mean + max pooling over all hidden states** instead of only the last state. Max-pooling picks up strong local cues
  ("waste of time"), and mean-pooling summarises the overall tone. This also avoids the long-range memory problem
  of reading 300 steps into one final state.
- **Padding:** sequences are left-padded, and padded positions are excluded from the pooling with an explicit mask built from the token ids.

## Techniques applied

**Pretrained embeddings.** Word2Vec Google News vectors loaded with Gensim cover 90.6 % of the 40k vocabulary.
- *Phase 1:* the embeddings are frozen while the GRU and head train (5 epochs max).
- *Phase 2:* the embeddings are unfrozen and the whole network is fine-tuned at a 10× lower learning rate (2 epochs max).

**Optimization**
- AdamW (lr 2.46e-3, weight decay 1e-4), gradient clipping `clipnorm=1.0`, batch size 128.
- `ReduceLROnPlateau` (×0.5 when validation loss stalls) and early stopping on validation loss (patience 2, then 1) with best-weight restore.
  In this run phase 1 stopped after epoch 5 and rolled back to epoch 3. The LR was halved once during phase 1.
- Regularization: spatial dropout, dropout and L2, all chosen by the tuner.

**Hyper-parameter tuning.** Bayesian optimization (Keras Tuner) ran 8 trials, each 2 epochs on 8,000 training reviews, scored by validation accuracy.

| Hyper-parameter | Search space | Selected |
|---|---|---|
| GRU units | 32, 64, 128 | **128** |
| GRU layers | 1–2 | **1** |
| Spatial dropout | 0.1–0.4 | **0.2** |
| Dropout | 0.2–0.5 | **0.2** |
| Dense units | 32, 64, 128 | **128** |
| L2 | 0, 1e-5, 1e-4 | **1e-5** |
| Learning rate | 3e-4 – 3e-3 (log) | **2.46e-3** |
| Weight decay | 1e-4, 1e-3, 1e-2 | **1e-4** |

All trials are listed in [`tuning_results.csv`](tuning_results.csv). Across trials, the larger and higher-LR settings did best.
The two runs with the lowest LR or highest weight decay came last.

## Training

![curves](training_curves.png)

The first 5 epochs train with frozen embeddings (best epoch 3: val acc 91.35 %). Fine-tuning the embeddings then raised validation accuracy to **92.2 %**.
In both phases the training accuracy keeps rising while validation loss turns up, so early stopping is what limits overfitting here.

## Run

```bash
python src/train.py --model gru --trials 8 --tune_samples 8000 --tune_epochs 2 --epochs_frozen 5 --epochs_finetune 2
```
