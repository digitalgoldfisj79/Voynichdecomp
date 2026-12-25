#!/bin/bash
# T37: build one Notation Five draw on the language B herbal pages and run the frozen scorecard parts on it.   Usage: s285_run_five.sh TAG SEED quick|full [options for s282]
cd /home/claude; export VSECTION='herbal B' VLEADE='' VLEADO=''; TAG=$1; SEED=$2; MODE=$3; shift 3; BASE="roles=1 look=4 fuse=0.1 fuse2=0.065 sheet=0.6 signs=own nsign=48"
python3 -I scripts/s282_notation_five.py $SEED work/T37/build_$TAG.pkl $BASE "$@" > work/T37/build_$TAG.log 2>&1 || { echo "BUILD FAILED $TAG"; exit 1; }
if [ "$MODE" = quick ]; then PARTS="links"; else PARTS="trees_0_20 consensus links glue order inventory"; rm -f work/s120_${TAG}_trees.jsonl; fi
for p in $PARTS; do python3 -I scripts/s283_scorecard_sec.py work/T37/build_$TAG.pkl $TAG ${p//_/ } > work/T37/card_${TAG}_${p%%_*}.log 2>&1 || echo "PART FAILED $TAG $p"; done
echo "$TAG | $(grep READ-BACK work/T37/build_$TAG.log | cut -c1-44) | $(grep '^built: vords' work/T37/build_$TAG.log | cut -c1-48) | $(grep '^built |' work/T37/card_${TAG}_links.log | cut -c1-118)"
