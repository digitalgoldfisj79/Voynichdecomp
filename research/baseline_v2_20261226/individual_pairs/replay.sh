#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c baseline_v1/SHA256SUMS.txt
sha256sum --quiet -c branch/FROZEN.sha256
sha256sum --quiet -c pairs/FREEZE.sha256
bash branch/compile.sh
node branch/trial.js init
node pairs/run.js init
node pairs/run.js train 0
seq 1 65 | xargs -P 5 -n1 node pairs/run.js train
python pairs/choose.py
node pairs/run.js export
sha256sum --quiet -c pairs/FREEZE.sha256
seq 0 15 | xargs -P 5 -n1 node pairs/controls.js
python pairs/start.py ctrl
bash pairs/validate.sh
python pairs/report.py detail distance grammar
python pairs/check.py
