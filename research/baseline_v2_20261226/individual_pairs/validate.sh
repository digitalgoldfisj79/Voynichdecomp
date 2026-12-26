#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c pairs/FREEZE.sha256
python pairs/restore.py
seq 0 15 | xargs -P 5 -n1 node pairs/run.js fresh
python pairs/start.py fresh &
one=$!
seq 0 9 | xargs -P 3 -n1 node pairs/run.js repeat
python pairs/start.py repeat &
two=$!
seq 0 15 | xargs -P 2 -n1 node pairs/run.js spare
python pairs/start.py spare
wait "$one"
wait "$two"
python pairs/grammar.py
