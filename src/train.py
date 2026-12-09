"""Hyper-parameter search + final training + evaluation for one architecture.

Examples
--------
python src/train.py --model cnn --trials 10
python src/train.py --model lstm --trials 8 --w2v_path GoogleNews-vectors-negative300.bin.gz
python src/train.py --model cnn --no_tune --emb_mode random --out models/cnn1d/ablation_random_emb

Pipeline
--------
1. Load / clean / split data (80/10/10, stratified, deduplicated).
2. Build the Word2Vec embedding matrix (Gensim).
3. Bayesian-optimisation hyper-parameter search (Keras Tuner) on a training
   subset, scored on the validation set.
4. Retrain the best configuration on the full training set in two phases:
     phase 1 - embeddings frozen  (learn the network on top of Word2Vec)
     phase 2 - embeddings unfrozen, 10x lower learning rate (fine-tuning)
   with AdamW, gradient clipping, ReduceLROnPlateau and early stopping.
5. Evaluate ONCE on the untouched test set and write the results files.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import keras
import keras_tuner as kt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from data import prepare
from embeddings import get_matrix
from models import BUILDERS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = {"lstm": "models/bilstm", "gru": "models/bigru", "cnn": "models/cnn1d",
               "transformer": "models/transformer"}


# --------------------------------------------------------------------------- #
# search spaces
# --------------------------------------------------------------------------- #
def sample_hparams(hp: kt.HyperParameters, model: str) -> dict:
    p = {
        "spatial_dropout": hp.Float("spatial_dropout", 0.1, 0.4, step=0.1),
        "dropout": hp.Float("dropout", 0.2, 0.5, step=0.1),
        "dense_units": hp.Choice("dense_units", [32, 64, 128]),
        "l2": hp.Choice("l2", [0.0, 1e-5, 1e-4]),
        "lr": hp.Float("lr", 3e-4, 3e-3, sampling="log"),
        "weight_decay": hp.Choice("weight_decay", [1e-4, 1e-3, 1e-2]),
    }
    if model in ("lstm", "gru"):
        p["rnn_units"] = hp.Choice("rnn_units", [32, 64, 128])
        p["rnn_layers"] = hp.Int("rnn_layers", 1, 2)
    elif model == "cnn":
        p["filters"] = hp.Choice("filters", [64, 128, 256])
        p["kernel_sizes"] = [int(k) for k in hp.Choice("kernel_sizes", ["3,4,5", "2,3,4", "3,5,7"]).split(",")]
        p["conv_layers"] = hp.Int("conv_layers", 1, 2)
    elif model == "transformer":
        p["d_model"] = hp.Choice("d_model", [64, 128])
        p["num_heads"] = hp.Choice("num_heads", [2, 4])
        p["num_blocks"] = hp.Int("num_blocks", 1, 2)
        p["ff_dim"] = hp.Choice("ff_dim", [128, 256])
        p["attn_dropout"] = hp.Choice("attn_dropout", [0.0, 0.1])
    return p


DEFAULTS = {  # used with --no_tune
    "lstm": dict(spatial_dropout=0.2, dropout=0.3, dense_units=64, l2=1e-5, lr=1e-3, weight_decay=1e-3,
                 rnn_units=64, rnn_layers=1),
    "gru": dict(spatial_dropout=0.2, dropout=0.3, dense_units=64, l2=1e-5, lr=1e-3, weight_decay=1e-3,
                rnn_units=64, rnn_layers=1),
    "cnn": dict(spatial_dropout=0.2, dropout=0.4, dense_units=64, l2=1e-5, lr=1e-3, weight_decay=1e-3,
                filters=128, kernel_sizes=[3, 4, 5], conv_layers=1),
    "transformer": dict(spatial_dropout=0.1, dropout=0.2, dense_units=64, l2=0.0, lr=5e-4, weight_decay=1e-2,
                        d_model=128, num_heads=4, num_blocks=1, ff_dim=256, attn_dropout=0.1),
}


def compile_model(m, lr, wd):
    m.compile(
        # AdamW = Adam + decoupled weight decay; clipnorm = gradient clipping
        optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=wd, clipnorm=1.0),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return m


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(BUILDERS))
    ap.add_argument("--csv", default=os.path.join(ROOT, "data", "IMDB Dataset.csv"))
    ap.add_argument("--w2v_path", default=None, help="GoogleNews .bin/.gz; omit to use gensim.downloader")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max_words", type=int, default=40000)
    ap.add_argument("--max_len", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=128)
    # tuning
    ap.add_argument("--no_tune", action="store_true")
    ap.add_argument("--hparams_from", default=None, help="best_hparams.json to reuse (implies --no_tune)")
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--tune_samples", type=int, default=10000)
    ap.add_argument("--tune_epochs", type=int, default=3)
    # final training
    ap.add_argument("--epochs_frozen", type=int, default=8)
    ap.add_argument("--epochs_finetune", type=int, default=4)
    ap.add_argument("--emb_mode", default="w2v", choices=["w2v", "w2v_frozen", "random"],
                    help="w2v: frozen then fine-tuned | w2v_frozen: never unfrozen | random: no pretraining")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = os.path.join(ROOT, a.out or DEFAULT_OUT[a.model])
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(ROOT, "cache")
    keras.utils.set_random_seed(a.seed)

    d = prepare(a.csv, cache, a.max_words, a.max_len)
    emb, coverage = get_matrix(d["vocab"], cache, a.w2v_path)
    if a.emb_mode == "random":
        rng = np.random.default_rng(a.seed)
        emb = rng.normal(0, emb[2:].std(), size=emb.shape).astype("float32")
        emb[0] = 0
    Xtr, ytr, Xva, yva, Xte, yte = (d[k] for k in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"))
    print(f"train {Xtr.shape} val {Xva.shape} test {Xte.shape} | w2v coverage {coverage:.1%}")

    build = BUILDERS[a.model]

    # ------------------------------------------------------------ tuning ----
    tuning_info = None
    if a.hparams_from:
        best = json.load(open(os.path.join(ROOT, a.hparams_from)))
    elif a.no_tune:
        best = dict(DEFAULTS[a.model])
    else:
        def hypermodel(hp):
            p = sample_hparams(hp, a.model)
            return compile_model(build(p, emb, a.max_len), p["lr"], p["weight_decay"])

        tuner = kt.BayesianOptimization(
            hypermodel, objective="val_accuracy", max_trials=a.trials, seed=a.seed,
            directory=os.path.join(cache, "tuning"), project_name=a.model, overwrite=True,
        )
        idx = np.random.default_rng(a.seed).permutation(len(Xtr))[: a.tune_samples]
        t0 = time.time()
        tuner.search(Xtr[idx], ytr[idx], validation_data=(Xva, yva), epochs=a.tune_epochs,
                     batch_size=a.batch_size, verbose=2,
                     callbacks=[keras.callbacks.EarlyStopping("val_accuracy", patience=1)])
        rows = []
        for t in tuner.oracle.get_best_trials(a.trials):
            rows.append({"trial": t.trial_id, "val_accuracy": t.score, **t.hyperparameters.values})
        pd.DataFrame(rows).to_csv(os.path.join(out, "tuning_results.csv"), index=False)
        best = sample_hparams(tuner.get_best_hyperparameters(1)[0], a.model)
        tuning_info = {"method": "Bayesian optimisation (Keras Tuner)", "trials": a.trials,
                       "train_subset": int(len(idx)), "epochs_per_trial": a.tune_epochs,
                       "best_val_accuracy": float(rows[0]["val_accuracy"]),
                       "search_minutes": round((time.time() - t0) / 60, 1)}
        keras.backend.clear_session()
        keras.utils.set_random_seed(a.seed)
    json.dump(best, open(os.path.join(out, "best_hparams.json"), "w"), indent=2)
    print("hyper-parameters:", best)

    # ----------------------------------------------------- final training ----
    model = build(best, emb, a.max_len)
    if a.emb_mode == "random":
        model.get_layer("w2v_embedding").trainable = True
    compile_model(model, best["lr"], best["weight_decay"])
    model.summary(print_fn=lambda s, **k: open(os.path.join(out, "model_summary.txt"), "a").write(s + "\n"))
    ckpt = os.path.join(cache, f"{os.path.basename(out)}_best.keras")

    class KeepBest(keras.callbacks.Callback):
        """EarlyStopping only restores the best weights when it *triggers*; if a
        phase ends on its epoch limit the last epoch's weights would be kept.
        This callback always restores the lowest-val-loss weights at the end."""
        def on_train_begin(self, logs=None):
            self.best, self.w = np.inf, None
        def on_epoch_end(self, epoch, logs=None):
            if logs["val_loss"] < self.best:
                self.best, self.w = logs["val_loss"], self.model.get_weights()
        def on_train_end(self, logs=None):
            if self.w is not None:
                self.model.set_weights(self.w)

    def callbacks(patience):
        return [
            KeepBest(),
            keras.callbacks.EarlyStopping("val_loss", patience=patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=1, min_lr=1e-6),
            keras.callbacks.ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True),
        ]

    t0 = time.time()
    h1 = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=a.epochs_frozen,
                   batch_size=a.batch_size, callbacks=callbacks(2), verbose=2)
    hist = pd.DataFrame(h1.history)
    hist["phase"] = "frozen" if a.emb_mode != "random" else "train"

    if a.emb_mode == "w2v" and a.epochs_finetune > 0:
        # phase 2: unfreeze Word2Vec embeddings and fine-tune with a 10x lower LR
        model.get_layer("w2v_embedding").trainable = True
        compile_model(model, best["lr"] * 0.1, best["weight_decay"])
        h2 = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=a.epochs_finetune,
                       batch_size=a.batch_size, callbacks=callbacks(1), verbose=2)
        h2 = pd.DataFrame(h2.history)
        h2["phase"] = "finetune"
        hist = pd.concat([hist, h2], ignore_index=True)
    train_min = (time.time() - t0) / 60
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    if "learning_rate" not in hist:
        hist["learning_rate"] = np.nan
    hist.to_csv(os.path.join(out, "history.csv"), index=False)

    # ------------------------------------------------------- evaluation -----
    t0 = time.time()
    p_te = model.predict(Xte, batch_size=512, verbose=0).ravel()
    infer_ms = (time.time() - t0) / len(Xte) * 1000
    p_va = model.predict(Xva, batch_size=512, verbose=0).ravel()
    yhat = (p_te >= 0.5).astype(int)
    cm = confusion_matrix(yte, yhat)
    res = {
        "model": model.name, "embedding_mode": a.emb_mode,
        "embedding": "word2vec-google-news-300" if a.emb_mode != "random" else "random init (trainable)",
        "w2v_vocab_coverage": round(coverage, 4),
        "trainable_params_final": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "total_params": int(model.count_params()),
        "hyperparameters": best, "tuning": tuning_info,
        "epochs_run": int(len(hist)), "train_minutes_cpu": round(train_min, 1),
        "inference_ms_per_review_cpu": round(infer_ms, 3),
        "val": {"accuracy": round(accuracy_score(yva, p_va >= 0.5), 4),
                "roc_auc": round(roc_auc_score(yva, p_va), 4)},
        "test": {
            "accuracy": round(accuracy_score(yte, yhat), 4),
            "precision": round(precision_score(yte, yhat), 4),
            "recall": round(recall_score(yte, yhat), 4),
            "f1": round(f1_score(yte, yhat), 4),
            "roc_auc": round(roc_auc_score(yte, p_te), 4),
            "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
            "n": int(len(yte)),
        },
    }
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=2)
    open(os.path.join(out, "classification_report.txt"), "w").write(
        classification_report(yte, yhat, target_names=["negative", "positive"], digits=4))
    plot_curves(hist, out, model.name)
    print(json.dumps(res["test"], indent=2))


def plot_curves(hist, out, title):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, axis in (("loss", ax[0]), ("accuracy", ax[1])):
        axis.plot(hist["epoch"], hist[k], "o-", label="train")
        axis.plot(hist["epoch"], hist[f"val_{k}"], "o-", label="validation")
        if (hist["phase"] == "finetune").any():
            x = hist.loc[hist["phase"] == "finetune", "epoch"].min() - 0.5
            axis.axvline(x, color="grey", ls="--", lw=1)
            axis.text(x + 0.1, axis.get_ylim()[1], " unfreeze\n embeddings", va="top", fontsize=8, color="grey")
        axis.set_xlabel("epoch"); axis.set_title(k); axis.legend(); axis.grid(alpha=.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "training_curves.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
