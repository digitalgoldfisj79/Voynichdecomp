#!/bin/bash
# T40: build one Notation Seven draw on the language B herbal pages, run the frozen scorecard parts and the three further rows.   Usage: s301_run_six.sh TAG SEED quick|full [options for s304]
cd /home/claude; export VSECTION='herbal B' VLEADE='' VLEADO=''; TAG=$1; SEED=$2; MODE=$3; shift 3; BASE="roles=1 look=4 fuse=0.1 fuse2=0.065 sheet=0.6 signs=own"
python3 -I scripts/s311_notation_seven.py $SEED work/T40/build_$TAG.pkl $BASE "$@" > work/T40/build_$TAG.log 2>&1 || { echo "BUILD FAILED $TAG"; exit 1; }
if [ "$MODE" = quick ]; then PARTS="links"; else PARTS="trees_0_20 consensus links glue order inventory"; rm -f work/s120_${TAG}_trees.jsonl; fi
for p in $PARTS; do python3 -I scripts/s283_scorecard_sec.py work/T40/build_$TAG.pkl $TAG ${p//_/ } > work/T40/card_${TAG}_${p%%_*}.log 2>&1 || echo "PART FAILED $TAG $p"; done
python3 -I scripts/s300_new_rows.py work/T40/rows_$TAG.json 20 "$TAG=work/T40/build_$TAG.pkl" > work/T40/rows_$TAG.log 2>&1 || echo "ROWS FAILED $TAG"
echo "$TAG | $(grep READ-BACK work/T40/build_$TAG.log | cut -c1-44) | $(grep '^built: vords' work/T40/build_$TAG.log | cut -c1-48) | $(grep '^built |' work/T40/card_${TAG}_links.log | cut -c1-118) | $(cut -c11-200 work/T40/rows_$TAG.log)"
