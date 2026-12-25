#!/bin/bash
# T44: the card parts and the three further rows for the Naibbe chunks poured into one half's layout.   Usage: s350_naibbe_card.sh n|c
cd /home/claude; export VSECTION='herbal B' VLEADE='' VLEADO=''
for T in ab ba; do RS=$([ $T = ab ] && echo herbalBhB || echo herbalBhA)
  for i in 0 1 2 3 4; do TAG=$1${T}_$i; rm -f work/s120_${TAG}_trees.jsonl
    for p in trees_0_20 consensus links glue order inventory; do python3 -I scripts/s283_scorecard_sec.py work/T41/build_$TAG.pkl $TAG ${p//_/ } > work/T41/card_${TAG}_${p%%_*}.log 2>&1 || echo "PART FAILED $TAG $p"; done
    RSEC=$RS python3 -I scripts/s300_new_rows.py work/T41/rows_$TAG.json 20 "$TAG=work/T41/build_$TAG.pkl" > work/T41/rows_$TAG.log 2>&1 || echo "ROWS FAILED $TAG"
    echo "$TAG | $(grep '^built |' work/T41/card_${TAG}_links.log | cut -c1-118) | $(cut -c11-180 work/T41/rows_$TAG.log)"
  done
done
