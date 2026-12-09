# 1D CNN: multi-kernel convolutional network

A 1D convolutional network in the style of Kim (2014), *Convolutional Neural Networks for Sentence Classification*.
Each convolution filter works as a learned n-gram detector ("not worth", "highly recommend it") that slides over the review.
Global max-pooling then keeps the strongest match anywhere in the text.

**Test accuracy: 91.29 %** · F1 0.9131 · ROC-AUC 0.9724 → full numbers in [`results.md`](results.md) / [`results.json`](results.json)

## Architecture

```
token ids (300)
  → Embedding 40,000 × 300             Word2Vec (Google News), frozen → fine-tuned
  → SpatialDropout1D(0.3)
  → three parallel branches, one per n-gram size k ∈ {3, 4, 5}:
        Conv1D(128 filters, kernel k, no bias) → BatchNorm → ReLU → GlobalMaxPooling1D   → 128
  → Concatenate                         → 384
  → Dropout(0.2)
  → Dense(64, ReLU) → Dropout(0.2) → Dense(1, sigmoid)
```

| Part | Parameters |
|---|---|
| Embedding | 12,000,000 (frozen in phase 1, trainable in phase 2) |
| Conv k=3 / k=4 / k=5 | 115,200 / 153,600 / 192,000 |
| BatchNorm (3×) | 1,536 |
| Dense head | 24,705 |
| **Total** | **12,487,041** |

Design choices:
- **Parallel kernels of size 3, 4 and 5** capture tri-, four- and five-gram patterns at the same time.
- **Global max-pooling over time:** the model is position-invariant, so a strong phrase counts wherever it appears in the review.
  It is also very fast: unlike an RNN, all positions are computed in parallel.
- **BatchNorm after each convolution** (bias dropped, since BN's shift replaces it) stabilises and speeds up training.

## Techniques applied

**Pretrained embeddings.** Word2Vec via Gensim (90.6 % vocabulary coverage).
- *Phase 1:* frozen embeddings, up to 5 epochs.
- *Phase 2:* unfrozen embeddings, fine-tuned at a 10× lower LR, up to 2 epochs.
- An ablation below measures what each step adds.

**Optimization**
- AdamW (lr 2.32e-3, weight decay 1e-3), gradient clipping `clipnorm=1.0`, batch size 128.
- `ReduceLROnPlateau` on validation loss and early stopping. A `KeepBest` callback restores the best weights at the end of each phase.
- Regularization: spatial dropout 0.3, dropout 0.2 (twice), no L2 (tuned). Normalization: BatchNorm.

**Hyper-parameter tuning.** Bayesian optimization (Keras Tuner) ran 8 trials × 2 epochs on 8,000 training reviews.

| Hyper-parameter | Search space | Selected |
|---|---|---|
| Filters per kernel size | 64, 128, 256 | **128** |
| Kernel-size set | {3,4,5}, {2,3,4}, {3,5,7} | **{3,4,5}** |
| Conv layers per branch | 1–2 | **1** |
| Spatial dropout | 0.1–0.4 | **0.3** |
| Dropout | 0.2–0.5 | **0.2** |
| Dense units | 32, 64, 128 | **64** |
| L2 | 0, 1e-5, 1e-4 | **0** |
| Learning rate | 3e-4 – 3e-3 (log) | **2.32e-3** |
| Weight decay | 1e-4, 1e-3, 1e-2 | **1e-3** |

**Caveat about this search** ([`tuning_results.csv`](tuning_results.csv)): the CNN search was the least informative of the four.
Half of the trials ended between 50 % and 58 % validation accuracy (chance level), and only two passed 70 %.
The best configuration was the first, randomly drawn trial.
The likely cause is BatchNorm combined with the tiny trial budget. Each trial runs only ~126 optimizer steps, and with a low LR
BatchNorm's moving averages (momentum 0.99) have not yet caught up with the changing activations. The model then evaluates badly in inference mode,
even when training accuracy is fine. The winning trial had the highest LR in the set.
With the full training set (310 steps per epoch) the chosen model reached 88 % validation accuracy after one epoch.
A fairer CNN search would use more steps per trial, or a lower BatchNorm momentum during tuning.

## Training

![curves](training_curves.png)

Validation loss decreased in every epoch: 90.76 % at the end of the frozen phase and **91.73 %** after fine-tuning.
The model was stopped by the epoch budget, not by early stopping, so more epochs would probably help.
This was the fastest network to train: 19 minutes in total, ~2.4 min per epoch with frozen embeddings.

## Embedding ablation

Same architecture and tuned hyper-parameters, same 7-epoch budget. Only the embedding layer changes.
Full results: [`ablation_w2v_frozen/`](ablation_w2v_frozen/results.md), [`ablation_random_emb/`](ablation_random_emb/results.md).

| Embedding | Test acc. | Test F1 | Test ROC-AUC | Best val acc. | Trainable params |
|---|---|---|---|---|---|
| Random init, trained from scratch | 90.20 % | 0.8994 | 0.9677 | 90.74 % (epoch 3) | 12.49 M |
| Word2Vec, frozen throughout | 90.46 % | 0.9072 | 0.9683 | 91.09 % (epoch 6) | 0.49 M |
| **Word2Vec, frozen → fine-tuned (main model)** | **91.29 %** | **0.9131** | **0.9724** | **91.73 %** (epoch 7) | 0.49 M → 12.49 M |

What the pretrained vectors contribute:
- **+1.1 points over random initialization** for the two-phase Word2Vec setup. The gain is modest because 40k labelled reviews are enough to
  learn useful task-specific embeddings from scratch. Pretrained vectors would matter more with less labelled data.
- **They mainly regularize.** With random embeddings the model has 12.5 M free parameters from the first step. It peaked at epoch 3
  (train AUC 0.955), then overfit (train AUC 0.989 by epoch 5 while validation loss rose), and early stopping cut it off.
  Starting from frozen Word2Vec leaves only 0.49 M trainable parameters, so validation loss kept falling for 6–7 epochs.
- **Fine-tuning is worth doing, and it should come after the frozen phase.** Frozen Word2Vec alone is only slightly better than random. The Google News vectors
  were trained to capture general meaning, not sentiment ("good" and "bad" appear in similar contexts and so get similar vectors).
  A short, low-LR fine-tuning phase adapts them to the task, giving +0.8 points over keeping them frozen.

## Run

```bash
python src/train.py --model cnn --trials 8 --tune_samples 8000 --tune_epochs 2 --epochs_frozen 5 --epochs_finetune 2
```
