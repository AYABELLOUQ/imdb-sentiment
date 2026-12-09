# IMDB Movie Review Sentiment Classification

Assignment 4: binary sentiment classification (positive / negative) on the
[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews),
comparing four neural architectures that all use **pretrained Word2Vec embeddings**
(Google News, 300-d, loaded with Gensim). Each architecture is **hyper-parameter tuned**
and trained with the same set of **optimization techniques**.

| Folder | Architecture | README | Results |
|---|---|---|---|
| [`models/bilstm`](models/bilstm) | Bidirectional LSTM (RNN variant) | [README](models/bilstm/README.md) | [results.md](models/bilstm/results.md) · [results.json](models/bilstm/results.json) |
| [`models/bigru`](models/bigru) | Bidirectional GRU (RNN variant) | [README](models/bigru/README.md) | [results.md](models/bigru/results.md) · [results.json](models/bigru/results.json) |
| [`models/cnn1d`](models/cnn1d) | Multi-kernel 1D CNN | [README](models/cnn1d/README.md) | [results.md](models/cnn1d/results.md) · [results.json](models/cnn1d/results.json) |
| [`models/transformer`](models/transformer) | Transformer encoder | [README](models/transformer/README.md) | [results.md](models/transformer/results.md) · [results.json](models/transformer/results.json) |
| [`models/baseline_tfidf`](models/baseline_tfidf) | TF-IDF + logistic regression (reference only) | (this README) | [results.json](models/baseline_tfidf/results.json) |

## Results

All numbers are on the same held-out **test set** (4,959 reviews), evaluated once after training.

| Model | Test accuracy | F1 | ROC-AUC | Params (trainable at end) | Train time (2 CPU cores) |
|---|---|---|---|---|---|
| **BiGRU** | **92.32 %** | **0.9234** | **0.9771** | 12.40 M | 30 min |
| 1D CNN | 91.29 % | 0.9131 | 0.9724 | 12.49 M | 19 min |
| BiLSTM | 91.13 % | 0.9135 | 0.9723 | 12.10 M | 11 min |
| Transformer | 88.53 % | 0.8838 | 0.9560 | 12.36 M | 56 min |
| *TF-IDF + logistic regression (reference)* | *91.55 %* | *0.9167* | *0.9721* | — | < 1 min |

Train times exclude the hyper-parameter search (12–23 min per model). 12 M of each model's parameters are the 40,000 × 300 Word2Vec embedding table.

![comparison](comparison.png)

**Embedding ablation (1D CNN, same hyper-parameters):** random init 90.20 % → Word2Vec frozen 90.46 % → Word2Vec frozen then fine-tuned **91.29 %**.

**Takeaways**
- The **BiGRU** is the best model and the only one clearly ahead of the strong TF-IDF baseline. Fine-tuning the Word2Vec embeddings
  added about 1 point of validation accuracy on top of the frozen phase.
- The **1D CNN** and **BiLSTM** are about tied (91.1–91.3 %), and both were still improving when the epoch budget ran out.
  The CNN is the best accuracy-per-minute option.
- The **Transformer** trained from scratch is the weakest. Self-attention has little built-in bias toward local word order and needs more data
  or pretraining. Pretrained encoders such as BERT reach 94 %+ on this dataset.
- **Pretrained embeddings** help most as a regularizer and a good starting point. With random embeddings the CNN overfits after 3 epochs.
  The best results come from training with them frozen first, then fine-tuning at a low learning rate.
- On a dataset this size a well-tuned bag-of-n-grams model is hard to beat. Three of the four networks land within ±0.8 points of it.

## Pipeline (shared by all models)

**Data** (`src/data.py`)
- 50,000 reviews, minus 418 exact duplicates → **49,582** reviews (balanced, 50.2 % positive).
- Stratified **80 / 10 / 10** split (seed 42): 39,665 train / 4,958 validation / 4,959 test.
  The test set is used **once**, after training; tuning, early stopping and LR scheduling only see the validation set.
- Cleaning: strip HTML tags (`<br />`) and URLs, lowercase. Tokens: words (keeping contractions such as `don't`), numbers, `!` and `?`.
- Vocabulary: 40,000 most frequent training tokens (min. frequency 2); id 0 = padding, id 1 = unknown.
- Sequence length **300** tokens (median review = 175 tokens; 77 % of reviews fit completely).
  Longer reviews keep their **last** 300 tokens, because the verdict is usually at the end. Padding goes on the left.

**Pretrained embeddings** (`src/embeddings.py`)
- Google News **Word2Vec** (300-d) via Gensim → a 40,000 × 300 embedding matrix.
- Lookup tries `word`, `Word`, `WORD` (the Google vectors are case-sensitive): **90.6 %** of the vocabulary gets a pretrained vector.
  The rest get small random vectors with the same spread, and padding stays all zeros.

**Optimization techniques** (`src/train.py`, applied to every model)

| Technique | How it is used |
|---|---|
| AdamW optimizer | Adam with decoupled weight decay (weight decay is tuned) |
| Gradient clipping | `clipnorm=1.0`, which keeps the recurrent models stable |
| Mini-batch training | batch size 128 |
| Learning-rate scheduling | `ReduceLROnPlateau` halves the LR when validation loss stops improving |
| Early stopping | on validation loss, restoring the best weights |
| Two-phase transfer learning | phase 1 trains with the Word2Vec embeddings **frozen**; phase 2 **unfreezes** them and fine-tunes at a 10× lower LR |
| Regularization | SpatialDropout1D on embeddings, dropout, L2 on weights (all tuned) |
| Normalization | BatchNorm (CNN), pre-LayerNorm (Transformer) |
| Checkpointing | the best validation-loss model is saved during training |

**Hyper-parameter tuning**: Bayesian optimization with Keras Tuner (8 trials per architecture).
Each trial trains 2 epochs on an 8,000-review training subset with frozen embeddings, and trials are ranked by validation accuracy.
The search spaces are listed in each model README. The best configuration is then retrained on the full training set.

**Embedding ablation**: to measure what the pretrained vectors contribute, the tuned 1D CNN (the fastest model to train) is retrained with
(a) Word2Vec frozen for the whole run and (b) randomly initialized embeddings. See [`models/cnn1d/README.md`](models/cnn1d/README.md).

## Repository layout

```
├── README.md                  ← this file
├── requirements.txt
├── run_all.sh                 ← reproduces every result
├── results_summary.csv        ← one row per run
├── comparison.png
├── data/README.md             ← how to download the dataset
├── src/
│   ├── data.py                ← cleaning, tokenisation, split, vocabulary, encoding
│   ├── embeddings.py          ← Word2Vec (Gensim) → embedding matrix
│   ├── models.py              ← the four architectures
│   ├── train.py               ← tuning + two-phase training + evaluation
│   ├── baseline_tfidf.py      ← classical reference model
│   └── report.py              ← writes results.md files + summary table/plot
├── logs/                      ← full console logs of the runs
└── models/<model>/
    ├── README.md              ← architecture + techniques
    ├── results.md             ← readable results
    ├── results.json           ← machine-readable results
    ├── best_hparams.json, tuning_results.csv, history.csv
    ├── training_curves.png, classification_report.txt, model_summary.txt
```

## Reproducing

```bash
pip install -r requirements.txt
# 1. put the Kaggle CSV at data/IMDB Dataset.csv (see data/README.md)
# 2. run everything (Word2Vec is fetched by gensim on first use, ~1.6 GB)
bash run_all.sh
python src/report.py
# or a single model:
python src/train.py --model transformer --trials 8
```

The reported numbers come from a **CPU-only** run (2 cores, no GPU), so the tuning budget was kept small
(8 trials × 2 epochs on 8k reviews; at most 5 frozen + 2 fine-tuning epochs).
With a GPU, a larger search (`--trials 20 --tune_samples 20000 --tune_epochs 3`) and more epochs should add some accuracy.
