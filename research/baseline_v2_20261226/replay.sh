#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c baseline_v1/SHA256SUMS.txt
sha256sum --quiet -c branch/FROZEN.sha256
bash branch/compile.sh
node branch/trial.js init
seq 0 48 | xargs -P 5 -n1 node branch/trial.js dev
python branch/design.py
node branch/trial.js export
sha256sum --quiet -c branch/FROZEN.sha256
for stage in full sync reserve;do
 last=19
 if [[ $stage == full ]];then last=9;fi
 seq 0 "$last" | xargs -P 4 -n1 node branch/trial.js "$stage"
 python branch/make.py "$stage"
done
seq 0 19 | xargs -P 3 -n1 node branch/control.js
python branch/secondary_run.py
python branch/accelerate.py check
python branch/accelerate.py
python branch/replicate.py
python branch/score.py final
python branch/bounds.py
python branch/verify.py
