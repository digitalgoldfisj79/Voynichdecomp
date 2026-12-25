#!/bin/bash
# T41: one V9 draw with counts from one half and layouts of the other, the card parts and the three further rows.  Usage: s323_run_half.sh TAG SEED AB|BA|FULL [extra options]
cd /home/claude; TAG=$1; SEED=$2; DIR=$3; shift 3; A=$(python3 -c "import json;print(','.join(json.load(open('work/T41/halves.json'))['A']))"); B=$(python3 -c "import json;print(','.join(json.load(open('work/T41/halves.json'))['B']))")
export VSECTION='herbal B' VLEADE='' VLEADO=''
if [ $DIR = AB ]; then export VCOUNT=$A VTMPL=$B RSEC=herbalBhB; elif [ $DIR = BA ]; then export VCOUNT=$B VTMPL=$A RSEC=herbalBhA; else export RSEC=herbalB; fi
V9="roles=1 fuse=0.1 fuse2=0.065 sheet=0.6 signs=own nsign=120 deal=sign tk=ctx dr=five blind=0.18 pmix=0.45 lean=6 look=8 less=0.15"
python3 -I scripts/s322_notation_seven_half.py $SEED work/T41/build_$TAG.pkl $V9 "$@" > work/T41/build_$TAG.log 2>&1 || { echo "BUILD FAILED $TAG"; exit 1; }
rm -f work/s120_${TAG}_trees.jsonl
for p in trees_0_20 consensus links glue order inventory; do python3 -I scripts/s283_scorecard_sec.py work/T41/build_$TAG.pkl $TAG ${p//_/ } > work/T41/card_${TAG}_${p%%_*}.log 2>&1 || echo "PART FAILED $TAG $p"; done
python3 -I scripts/s300_new_rows.py work/T41/rows_$TAG.json 20 "$TAG=work/T41/build_$TAG.pkl" > work/T41/rows_$TAG.log 2>&1 || echo "ROWS FAILED $TAG"
echo "$TAG | $(grep READ-BACK work/T41/build_$TAG.log | cut -c1-44) | $(grep '^built |' work/T41/card_${TAG}_links.log | cut -c1-118) | $(cut -c11-200 work/T41/rows_$TAG.log)"
