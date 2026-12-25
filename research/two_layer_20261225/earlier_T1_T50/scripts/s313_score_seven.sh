#!/bin/bash
# T40: the scored draws.  Usage: s313_score_seven.sh a|b
cd /home/claude; S=(20261222 1 2 3 4); V="tk=ctx dr=five blind=0.18 pmix=0.45"
if [ "$1" = a ]; then for i in 0 1 2 3 4; do scripts/s312_run_seven.sh w9_$i ${S[$i]} full nsign=120 deal=sign $V lean=6 look=8 less=0.15; done; for i in 0 1 2; do scripts/s312_run_seven.sh w9b_$i ${S[$i]} full nsign=120 deal=sign $V lean=6 look=8; done
else for i in 0 1 2 3 4; do scripts/s312_run_seven.sh w9a_$i ${S[$i]} full nsign=160 deal=fam open=first gam=0.5 $V; done; for i in 3 4; do scripts/s312_run_seven.sh w9b_$i ${S[$i]} full nsign=120 deal=sign $V lean=6 look=8; done; fi
