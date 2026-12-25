#!/bin/bash
# T45: one desk draw (leaves from one half, layout of the other), then the card parts and the three further rows.  Usage: s361_run_desk.sh TAG SEED AB|BA [options]
cd /home/claude; TAG=$1; SEED=$2; DIR=$3; shift 3; export VSECTION='herbal B' VLEADE='' VLEADO=''
if [ $DIR = AB ]; then export RSEC=herbalBhB; else export RSEC=herbalBhA; fi
python3 -I scripts/s360_desk_writer.py $DIR $SEED work/T41/build_$TAG.pkl "$@" > work/T41/build_$TAG.log 2>&1 || { echo "BUILD FAILED $TAG"; exit 1; }
rm -f work/s120_${TAG}_trees.jsonl
for p in trees_0_20 consensus links glue order inventory; do python3 -I scripts/s283_scorecard_sec.py work/T41/build_$TAG.pkl $TAG ${p//_/ } > work/T41/card_${TAG}_${p%%_*}.log 2>&1 || echo "PART FAILED $TAG $p"; done
python3 -I scripts/s300_new_rows.py work/T41/rows_$TAG.json 20 "$TAG=work/T41/build_$TAG.pkl" > work/T41/rows_$TAG.log 2>&1 || echo "ROWS FAILED $TAG"
echo "$TAG | $(grep READ-BACK work/T41/build_$TAG.log | cut -c1-44) | $(grep '^built |' work/T41/card_${TAG}_links.log | cut -c1-118) | $(cut -c11-200 work/T41/rows_$TAG.log)"
