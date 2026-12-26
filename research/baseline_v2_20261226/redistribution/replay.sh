#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c baseline_v1/SHA256SUMS.txt
sha256sum --quiet -c pairs/FREEZE.sha256
sha256sum --quiet -c balance/FREEZE.sha256
bash branch/compile.sh
node balance/run.js init
node balance/run.js dev 0
seq 1 85 | xargs -P 4 -n1 node balance/run.js dev
python balance/select_card.py
node balance/test.js export
sha256sum --quiet -c balance/FREEZE.sha256
seq 0 11 | xargs -P 4 -n1 node balance/controls.js
python balance/scorebooks.py 12 baseB priorB
bash balance/validate.sh
seq 0 11 | xargs -P 3 -n1 node balance/equal53.js newB
python balance/extra.py
python balance/statsB.py all
python balance/check.py
python balance/bounds.py
python balance/sections.py
