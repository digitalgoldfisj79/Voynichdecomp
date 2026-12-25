#!/bin/bash
# T39: the scored draws.  Usage: s305_score_six.sh a|b    (a: V7a and V7 on the V6 key; b: V8a and V8 on the ending key)
cd /home/claude; S=(20261222 1 2 3 4); V6="nsign=48 deal=kind tk=ctx dr=five blind=0.18"; V8="nsign=120 deal=sign tk=ctx dr=five blind=0.18"
for i in 0 1 2 3 4; do
  if [ "$1" = a ]; then scripts/s301_run_six.sh w7a_$i ${S[$i]} full $V6 once=1; scripts/s301_run_six.sh w7_$i ${S[$i]} full $V6 once=1 pmix=0.5
  else scripts/s301_run_six.sh w8a_$i ${S[$i]} full $V8; scripts/s301_run_six.sh w8_$i ${S[$i]} full $V8 pmix=0.45; fi
done
