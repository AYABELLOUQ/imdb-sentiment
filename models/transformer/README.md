# Transformer encoder

A small Transformer encoder trained from scratch on top of Word2Vec embeddings. Self-attention lets every token look at
every other token in one step, so the model has no recurrence at all.

**Test accuracy: 88.53 %** · F1 0.8838 · ROC-AUC 0.9560 → full numbers in [`results.md`](results.md) / [`results.json`](results.json)

## Architecture

```
token ids (300)
  → Embedding 40,000 × 300             Word2Vec (Google News), frozen → fine-tuned
  → SpatialDropout1D(0.1)
  → Dense(128)                         project 300-d Word2Vec space → d_model = 128
  → + learned positional embedding (300 × 128)
  → 2 × Transformer block (pre-LayerNorm):
        x = x + Dropout(MultiHeadAttention(LN(x)))      4 heads × 32 dims, padding keys masked
        x = x + FFN(LN(x))                              Dense(256, GELU) → Dropout(0.3) → Dense(128)
  → LayerNorm
  → MaskedPooling: [mean ‖ max] over non-padding positions → 256
  → Dense(64, ReLU) → Dropout(0.3) → Dense(1, sigmoid)
```

| Part | Parameters |
|---|---|
| Embedding | 12,000,000 (frozen in phase 1, trainable in phase 2) |
| Projection + positions | 76,928 |
| 2 encoder blocks | 264,960 |
| Final LayerNorm + head | 16,769 |
| **Total** | **12,358,657** |

Design choices:
- **Projection to d_model = 128:** the full 300-d Word2Vec vectors are kept as input, but attention runs in a smaller space. That cuts compute and parameters by more than half.
- **Learned positional embeddings:** attention itself is order-blind, so position information is added explicitly.
- **Padding mask** in every attention layer. Padding tokens are never attended to and are excluded from the pooling.
- **Pre-LayerNorm** blocks (normalise before attention/FFN, residual after) train more stably than the original post-LN design,
  especially without learning-rate warm-up.
- GELU activation in the feed-forward sublayer (as in BERT).

## Techniques applied

**Pretrained embeddings.** Word2Vec via Gensim (90.6 % vocabulary coverage).
- *Phase 1:* frozen embeddings, up to 5 epochs.
- *Phase 2:* unfrozen embeddings, fine-tuned at a 10× lower LR, up to 2 epochs.

**Optimization**
- AdamW (lr 1.14e-3, weight decay 1e-4), gradient clipping `clipnorm=1.0`, batch size 128.
- `ReduceLROnPlateau` on validation loss and early stopping with best-weight restore.
- Regularization: spatial dropout 0.1, dropout 0.3 (residual, FFN and head), attention dropout 0 (tuned). Normalization: LayerNorm.

**Hyper-parameter tuning.** Bayesian optimization (Keras Tuner) ran 8 trials × 2 epochs on 8,000 training reviews.

| Hyper-parameter | Search space | Selected |
|---|---|---|
| d_model | 64, 128 | **128** |
| Attention heads | 2, 4 | **4** |
| Encoder blocks | 1–2 | **2** |
| FFN width | 128, 256 | **256** |
| Attention dropout | 0, 0.1 | **0.0** |
| Spatial dropout | 0.1–0.4 | **0.1** |
| Dropout | 0.2–0.5 | **0.3** |
| Dense units | 32, 64, 128 | **64** |
| L2 | 0, 1e-5, 1e-4 | **0** |
| Learning rate | 3e-4 – 3e-3 (log) | **1.14e-3** |
| Weight decay | 1e-4, 1e-3, 1e-2 | **1e-4** |

The search ([`tuning_results.csv`](tuning_results.csv)) was much more sensitive than for the recurrent models: validation accuracy ranged from 50 % to 86 %.
Two trials never left chance level in 2 epochs. One had a very low LR (3.3e-4). The other combined the highest LR (2.3e-3) with a 1-block model.
The two best trials both used 2 blocks and 4 heads, with an LR around 1e-3.

## Training

![curves](training_curves.png)

| Phase | Epochs | Best val accuracy |
|---|---|---|
| Frozen embeddings | 1–5 | 88.46 % (epoch 3), lowest val loss at epoch 4 |
| Fine-tuning | 6–7 | **89.43 %** (epoch 6, restored) |

Note: in this run phase 1 ended on its 5-epoch limit, and the epoch-5 weights were slightly worse than epoch 4's.
EarlyStopping only restores the best weights when it triggers, so fine-tuning started from epoch 5.
A `KeepBest` callback was added to `train.py` after this run (it was used for the 1D CNN) and always restores the best weights at the end of each phase.

## Why it trails the recurrent models here

It is the weakest of the four networks: 3.8 points behind the BiGRU and 3 points behind the TF-IDF baseline. This is expected for this setup.
- Transformers have little built-in inductive bias (no notion of locality or order except the learned positions), so they need more data or pretraining.
  The well-known strong Transformer results on IMDB (~94–96 %) come from *pretrained* encoders such as BERT, not from an encoder trained from scratch on 40k reviews.
- On 2 CPUs each epoch took ~8 minutes, which allowed only 7 epochs. Training accuracy (92 %) was still climbing, so the model had not converged.
- No learning-rate warm-up was used. Warm-up plus a cosine schedule and a longer run would be the next things to try.

## Run

```bash
python src/train.py --model transformer --trials 8 --tune_samples 8000 --tune_epochs 2 --epochs_frozen 5 --epochs_finetune 2
```
