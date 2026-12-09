"""Build an embedding matrix from pretrained Word2Vec vectors (via Gensim).

Default source: Google News Word2Vec (3M words, 300-d), which is what
`gensim.downloader.load("word2vec-google-news-300")` returns.

You can either let gensim download it (~1.6 GB, cached in ~/gensim-data) or
point `--w2v_path` at an already-downloaded `.bin` / `.gz` file.
"""
from __future__ import annotations

import json
import os

import numpy as np


def load_word2vec(w2v_path: str | None = None, limit: int | None = 1_000_000):
    from gensim.models import KeyedVectors

    if w2v_path:
        # `limit` keeps only the N most frequent words -> much lower RAM use;
        # the first 1M Google-News words cover practically all IMDB vocabulary.
        return KeyedVectors.load_word2vec_format(w2v_path, binary=True, limit=limit)
    import gensim.downloader as api

    return api.load("word2vec-google-news-300")


def build_matrix(vocab: dict[str, int], kv, dim: int = 300, seed: int = 42):
    """Rows follow the vocab ids. Lookup tries the lowercase token, then
    Capitalised and UPPER forms, because Google-News vectors are case
    sensitive while our tokens are lowercased. Words without a vector get a
    small random vector (same scale as the pretrained ones) so they can still
    be learned during fine-tuning; the padding row stays zero."""
    rng = np.random.default_rng(seed)
    scale = float(np.std(kv.vectors[:50000]))
    M = rng.normal(0, scale, size=(len(vocab), dim)).astype("float32")
    M[0] = 0.0
    hits = 0
    for w, i in vocab.items():
        if i < 2:
            continue
        for form in (w, w.capitalize(), w.upper()):
            if form in kv.key_to_index:
                M[i] = kv[form]
                hits += 1
                break
    coverage = hits / (len(vocab) - 2)
    return M, coverage


def get_matrix(vocab, cache_dir, w2v_path=None, tag="w2v"):
    path = os.path.join(cache_dir, f"emb_{tag}_{len(vocab)}.npy")
    meta = path.replace(".npy", ".json")
    if os.path.exists(path):
        return np.load(path), json.load(open(meta))["coverage"]
    kv = load_word2vec(w2v_path)
    M, cov = build_matrix(vocab, kv)
    np.save(path, M)
    json.dump({"coverage": cov, "source": w2v_path or "word2vec-google-news-300"}, open(meta, "w"))
    return M, cov
