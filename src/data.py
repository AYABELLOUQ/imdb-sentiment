"""Data loading, cleaning, tokenisation and splitting for the IMDB 50K dataset.

The Kaggle file `IMDB Dataset.csv` has two columns: `review` (raw text with
HTML line breaks) and `sentiment` (`positive` / `negative`).

Everything here is deterministic (fixed seed), so every model is trained and
evaluated on exactly the same train / validation / test split.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
PAD, OOV = "<pad>", "<unk>"

_HTML = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
# words (with inner apostrophes, e.g. don't), numbers, and the two punctuation
# marks that carry sentiment signal in reviews.
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]")


def clean(text: str) -> str:
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    return text.lower()


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(clean(text))


def load_dataframe(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset="review").reset_index(drop=True)  # 418 exact dupes
    df["label"] = (df["sentiment"] == "positive").astype("int32")
    return df


def split(df: pd.DataFrame, val_frac=0.1, test_frac=0.1):
    """Stratified 80 / 10 / 10 split."""
    train_df, tmp = train_test_split(
        df, test_size=val_frac + test_frac, stratify=df["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        tmp, test_size=test_frac / (val_frac + test_frac), stratify=tmp["label"], random_state=SEED
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def build_vocab(token_lists, max_words: int, min_freq: int = 2) -> dict[str, int]:
    """Vocabulary from the TRAINING split only (no leakage). 0 = pad, 1 = OOV."""
    counts = Counter(t for toks in token_lists for t in toks)
    words = [w for w, c in counts.most_common() if c >= min_freq][: max_words - 2]
    vocab = {PAD: 0, OOV: 1}
    for w in words:
        vocab[w] = len(vocab)
    return vocab


def encode(token_lists, vocab: dict[str, int], max_len: int) -> np.ndarray:
    """Map tokens to ids and pad/truncate to `max_len`.

    Truncation keeps the *end* of long reviews (pre-truncation): reviewers
    usually state their verdict in the closing sentences.
    """
    out = np.zeros((len(token_lists), max_len), dtype="int32")
    for i, toks in enumerate(token_lists):
        ids = [vocab.get(t, 1) for t in toks][-max_len:]
        out[i, max_len - len(ids):] = ids  # left padding
    return out


def prepare(csv_path: str, cache_dir: str, max_words: int = 40000, max_len: int = 300):
    """Return dict with X/y for train/val/test plus the vocab. Cached to .npz."""
    os.makedirs(cache_dir, exist_ok=True)
    tag = f"w{max_words}_l{max_len}"
    npz, vjson = os.path.join(cache_dir, f"data_{tag}.npz"), os.path.join(cache_dir, f"vocab_{tag}.json")
    if os.path.exists(npz) and os.path.exists(vjson):
        d = dict(np.load(npz))
        d["vocab"] = json.load(open(vjson))
        return d

    df = load_dataframe(csv_path)
    tr, va, te = split(df)
    tok = {k: [tokenize(t) for t in part["review"]] for k, part in (("train", tr), ("val", va), ("test", te))}
    vocab = build_vocab(tok["train"], max_words)
    d = {
        "X_train": encode(tok["train"], vocab, max_len), "y_train": tr["label"].to_numpy(),
        "X_val": encode(tok["val"], vocab, max_len), "y_val": va["label"].to_numpy(),
        "X_test": encode(tok["test"], vocab, max_len), "y_test": te["label"].to_numpy(),
    }
    np.savez_compressed(npz, **d)
    json.dump(vocab, open(vjson, "w"))
    lens = np.array([len(t) for t in tok["train"]])
    stats = {
        "n_after_dedup": len(df), "train": len(tr), "val": len(va), "test": len(te),
        "vocab_size": len(vocab), "max_len": max_len,
        "train_len_median": int(np.median(lens)), "train_len_mean": float(lens.mean()),
        "train_len_p90": int(np.percentile(lens, 90)),
        "pct_reviews_fully_kept": float((lens <= max_len).mean() * 100),
        "train_positive_rate": float(tr["label"].mean()),
    }
    json.dump(stats, open(os.path.join(cache_dir, f"stats_{tag}.json"), "w"), indent=2)
    d["vocab"] = vocab
    return d
