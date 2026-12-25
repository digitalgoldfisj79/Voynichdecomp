#!/bin/bash
# T41 part 2: V10 = V9 + leans=1, five draws scored on one half with counts from the other.   Usage: s326_half_v10.sh A|B [TAGPREFIX extra options]
cd /home/claude; H=$1; P=${2:-x}; shift; shift; S=(20261222 1 2 3 4); D=$([ $H = B ] && echo AB || echo BA); T=$([ $H = B ] && echo ${P}ab || echo ${P}ba)
for i in 0 1 2 3 4; do scripts/s323_run_half.sh ${T}_$i ${S[$i]} $D "$@"; done
