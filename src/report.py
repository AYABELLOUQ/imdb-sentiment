"""Turn each model's results.json into a human-readable results.md, and build
the comparison table / chart used in the top-level README."""
import glob
import json
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {"bilstm": "BiLSTM", "bigru": "BiGRU", "cnn1d": "1D CNN", "transformer": "Transformer"}


def model_md(folder, r):
    t, cm = r["test"], r["test"]["confusion_matrix"]
    hp = "\n".join(f"| `{k}` | {v if not isinstance(v, float) else f'{v:.4g}'} |" for k, v in r["hyperparameters"].items())
    tune = r.get("tuning")
    tune_md = (f"- Method: {tune['method']}, {tune['trials']} trials, {tune['epochs_per_trial']} epochs each "
               f"on a {tune['train_subset']:,}-review training subset (embeddings frozen)\n"
               f"- Best validation accuracy during search: **{tune['best_val_accuracy']:.4f}**\n"
               f"- Search time: {tune['search_minutes']} min (CPU)\n"
               f"- All trials: [`tuning_results.csv`](tuning_results.csv)") if tune else \
        "- Not tuned in this run: the hyper-parameters below were reused (see the README)."
    report = open(os.path.join(folder, "classification_report.txt")).read()
    return f"""# Results: {r['model']}

Test set: {t['n']:,} held-out reviews, never used for training, tuning or early stopping.

| Metric | Test | Validation |
|---|---|---|
| Accuracy | **{t['accuracy']:.4f}** | {r['val']['accuracy']:.4f} |
| Precision | {t['precision']:.4f} | |
| Recall | {t['recall']:.4f} | |
| F1 | {t['f1']:.4f} | |
| ROC-AUC | {t['roc_auc']:.4f} | {r['val']['roc_auc']:.4f} |

## Confusion matrix (test, threshold 0.5)

| | predicted negative | predicted positive |
|---|---|---|
| **actual negative** | {cm['tn']} | {cm['fp']} |
| **actual positive** | {cm['fn']} | {cm['tp']} |

```
{report}```

## Training

- Embeddings: {r['embedding']} (mode `{r['embedding_mode']}`), vocabulary coverage {r['w2v_vocab_coverage']:.1%}
- Parameters: {r['total_params']:,} total, {r['trainable_params_final']:,} trainable at the end of training
- Epochs run (incl. fine-tuning, after early stopping): {r['epochs_run']}
- Training time: {r['train_minutes_cpu']} min on 2 CPU cores; inference {r['inference_ms_per_review_cpu']} ms / review
- Per-epoch log: [`history.csv`](history.csv) · curves: [`training_curves.png`](training_curves.png)

![training curves](training_curves.png)

## Hyper-parameter search

{tune_md}

### Selected hyper-parameters

| Hyper-parameter | Value |
|---|---|
{hp}
"""


def tidy_tuning_csvs():
    """Round float noise (e.g. 0.30000000000000004) in the tuner exports."""
    for f in glob.glob(os.path.join(ROOT, "models", "*", "tuning_results.csv")):
        df = pd.read_csv(f)
        for c in df.select_dtypes("float").columns:
            df[c] = df[c].round(6)
        df.to_csv(f, index=False)
    for f in glob.glob(os.path.join(ROOT, "models", "*", "best_hparams.json")):
        hp = json.load(open(f))
        json.dump({k: round(v, 6) if isinstance(v, float) else v for k, v in hp.items()}, open(f, "w"), indent=2)


def main():
    tidy_tuning_csvs()
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "models", "*", "results.json")) +
                    glob.glob(os.path.join(ROOT, "models", "*", "ablation_*", "results.json"))):
        folder = os.path.dirname(f)
        r = json.load(open(f))
        rel = os.path.relpath(folder, os.path.join(ROOT, "models"))
        if "hyperparameters" in r:
            open(os.path.join(folder, "results.md"), "w").write(model_md(folder, r))
            rows.append({"run": rel, "accuracy": r["test"]["accuracy"], "f1": r["test"]["f1"],
                         "roc_auc": r["test"]["roc_auc"], "params": r["total_params"],
                         "train_min": r["train_minutes_cpu"], "embedding": r["embedding_mode"]})
        else:
            rows.append({"run": rel, "accuracy": r["test"]["accuracy"], "f1": r["test"]["f1"],
                         "roc_auc": r["test"]["roc_auc"], "embedding": "tf-idf"})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results_summary.csv"), index=False)
    print(df.to_markdown(index=False))

    names = {**NAMES, "baseline_tfidf": "TF-IDF + LogReg\n(reference)"}
    main_runs = df[df.run.isin(names)].sort_values("accuracy")
    if len(main_runs):
        fig, ax = plt.subplots(figsize=(7, 3.4))
        colors = ["#B0B0B0" if r == "baseline_tfidf" else "#4C72B0" for r in main_runs.run]
        ax.barh([names[r] for r in main_runs.run], main_runs.accuracy * 100, color=colors)
        for i, v in enumerate(main_runs.accuracy * 100):
            ax.text(v + 0.05, i, f"{v:.2f}%", va="center", fontsize=9)
        lo = main_runs.accuracy.min() * 100 - 1
        ax.set_xlim(lo, main_runs.accuracy.max() * 100 + 1)
        ax.set_xlabel("test accuracy (%)")
        ax.set_title("IMDB sentiment: test accuracy by architecture")
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "comparison.png"), dpi=130)


if __name__ == "__main__":
    main()
