#!/bin/bash
# T25: build one Notation Four draw and run the frozen scorecard parts on it.   Usage: s144_run_four.sh TAG SEED [options for s142]
cd /home/claude; TAG=$1; SEED=$2; shift 2
python3 -I scripts/s142_notation_four.py $SEED work/T25_build_$TAG.pkl "$@" > work/T25_build_$TAG.log 2>&1 || { echo "BUILD FAILED $TAG"; exit 1; }
rm -f work/s120_${TAG}_trees.jsonl
for p in "trees 0 20" consensus links glue order inventory; do python3 -I scripts/s120_scorecard.py work/T25_build_$TAG.pkl $TAG $p > work/s120_${TAG}_$(echo $p | cut -d' ' -f1).log 2>&1 || echo "PART FAILED $TAG $p"; done
python3 -I scripts/s143_four_eval.py work/T25_build_$TAG.pkl 500 > /dev/null 2>&1; python3 -I scripts/s150_slope_eval.py work/T25_build_$TAG.pkl 200 > /dev/null 2>&1; echo "done $TAG $(date +%H:%M:%S)"
