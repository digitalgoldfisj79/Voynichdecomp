set -euo pipefail
sha256sum --quiet -c balance/FREEZE.sha256
seq 0 11|xargs -P 5 -n1 node balance/test.js newB
python balance/scorebooks.py 12 newBnext &
a=$!
python balance/aux.py &
b=$!
seq 0 15|xargs -P 3 -n1 node balance/test.js repB
seq 0 11|xargs -P 3 -n1 node balance/test.js resB
wait "$b"
python balance/scorebooks.py 16 repBnext
wait "$a"
