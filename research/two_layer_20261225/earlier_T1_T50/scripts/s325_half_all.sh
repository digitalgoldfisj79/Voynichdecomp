#!/bin/bash
# T41: targets of one half (the real pages read as a build) and the five draws scored on it.   Usage: s325_half_all.sh A|B     (A: scored half is A, counts from B;  B: scored half is B, counts from A)
cd /home/claude; H=$1; export VSECTION='herbal B' VLEADE='' VLEADO=''; S=(20261222 1 2 3 4)
rm -f work/s120_realh${H}_trees.jsonl
for p in trees_0_20 consensus links glue order inventory; do python3 -I scripts/s283_scorecard_sec.py work/T37/real_herbalBh$H.pkl realh$H ${p//_/ } > work/T41/card_realh${H}_${p%%_*}.log 2>&1 || echo "PART FAILED realh$H $p"; done
python3 -I scripts/s283_scorecard_sec.py work/T37/real_herbalBh${H}_tak.pkl realh${H}tak links > work/T41/card_realh${H}tak_links.log 2>&1 || echo "PART FAILED tak"
RSEC=herbalBh$H python3 -I scripts/s300_new_rows.py work/T41/rows_realh$H.json 20 "realh$H=work/T37/real_herbalBh$H.pkl" > work/T41/rows_realh$H.log 2>&1; echo "target $H | $(cat work/T41/rows_realh$H.log | cut -c1-220)"
D=$([ $H = B ] && echo AB || echo BA); T=$([ $H = B ] && echo hab || echo hba)
for i in 0 1 2 3 4; do scripts/s323_run_half.sh ${T}_$i ${S[$i]} $D; done
