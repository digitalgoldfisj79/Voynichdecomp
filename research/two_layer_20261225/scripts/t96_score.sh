# usage: t96_score.sh ROUND  -- scores every text in work/t95_txt not yet scored, two at a time
cd /home/claude/fresh_20261223; G=$PWD/ext_naibbe/repo/figure_utils/gaskell_bowern_2022; D=work/t96_42/$1; mkdir -p $D/p0 $D/p1 $D/r0 $D/r1; i=0
for f in work/t96_txt/*_final\ -\ *.txt; do b=$(basename "$f"); if ! ls work/t96_42/*/p?/"$b" >/dev/null 2>&1; then cp "$f" $D/p$((i%2))/; i=$((i+1)); fi; done; echo "texts to score $i"
printf '0\n1\n' | xargs -P 2 -I{} sh -c "cd $D/r{} && PYTHONPATH=/home/claude/fresh_20261223/work/t69_42/shim python3 $G/stats.py '../p{}/*.txt' > log.txt 2>&1"; wc -l $D/r*/metrics.csv | tail -1
