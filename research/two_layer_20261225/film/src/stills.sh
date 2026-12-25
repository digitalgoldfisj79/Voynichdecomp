cd /home/claude/film/engine
echo "room --at 0.8,5
others --at 5.5,9.2
over --at 2.6,5.0,9.5
book --at 3,8.6,14.8
table --at 5.6
dice --at 2.6,6.0,9.3,10.6,12.6,14.6
write --at 0.5,6,12,20
across --at 2,7,12
rules --at 3
hand --at 4
desk --at 1,5
paint --at 2.5,5,11
back --at 1,7.5,9.8
stats --at 4,18
end --at 5,10.8" | xargs -P2 -L1 python3 film.py
