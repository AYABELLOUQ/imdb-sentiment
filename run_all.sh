#!/usr/bin/env bash
# Reproduce every result in this repo (CPU budget settings used for the reported numbers).
# Optional: export W2V="--w2v_path /path/to/GoogleNews-vectors-negative300.bin.gz"
set -euo pipefail
cd "$(dirname "$0")"
COMMON="--trials 8 --tune_samples 8000 --tune_epochs 2 --epochs_frozen 5 --epochs_finetune 2 ${W2V:-}"

python src/baseline_tfidf.py
for m in gru lstm transformer cnn; do
  python src/train.py --model "$m" $COMMON 2>&1 | tee "logs/$m.log"
done

# Embedding ablation on the 1D CNN (same tuned hyper-parameters, only the embedding changes)
python src/train.py --model cnn --hparams_from models/cnn1d/best_hparams.json --emb_mode w2v_frozen \
  --epochs_frozen 7 --out models/cnn1d/ablation_w2v_frozen ${W2V:-} 2>&1 | tee logs/cnn_frozen.log
python src/train.py --model cnn --hparams_from models/cnn1d/best_hparams.json --emb_mode random \
  --epochs_frozen 7 --out models/cnn1d/ablation_random_emb ${W2V:-} 2>&1 | tee logs/cnn_random.log
