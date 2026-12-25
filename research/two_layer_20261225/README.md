# Two-layer strand: can a scribe write text like this from tables and dice?
Work of 21 to 25 December 2026 (Ed Bozzard with Claude). **Provisional: no fresh-chat attack has been made on it yet.**

**Baseline v1 (frozen 25 Dec 2026): `baseline_v1/BASELINE.md`.** Short state, read first: Supabase `handoff_docs`, key `voynich_two_layer_claude_20261225_HANDOVER`. Full log, corrections at the top: `RESULTS_fresh_20261223.md` (T51 to T129). Earlier log (T1 to T50): `earlier_T1_T50/4_RESULTS_running.md`.

## Where things are
| folder | what |
|---|---|
| `RESULTS_fresh_20261223.md` | everything tried, wrong turns included |
| `SUPER_GRAMMAR_READING.md` | the Super Grammar's rules as read for this build, and what was not read |
| `The_added_rules.md`, `T112_rules_for_the_scribe.md` | rules in words (the second is out of date) |
| `sim/build11/engine.js` | the present scribe, reader and figures. Use `join:2`, the two-line card |
| `work/t122_*_R4.json` | the present tables, nine sections, two halves each |
| `sim/test/t124_*.js`, `t125_score.js`, `scripts/t125_naibbe.py` | the 25 checks, and Naibbe through them |
| `scripts/t126_*.py`, `work/t126/` | both on Greshko's 42 measures: the texts, his script's figures, the scoring |
| `sim/build12/`, `sim/test/t127_*.js`, `work/t122_*_R10.json` | T127 and T128, the length-rhythm rules and the tie test (NOT adopted; build11 stays the best) |
| `results/` | every results table |
| `sheets/` | hand-trial sheets and the two-pager (OLD rules) |
| `sim/Voynich_scribe_simulator.html` | the simulator page (OLD rules) |
| `film/` | the film, phone size, and its source (OLD rules; its "close" verdicts are withdrawn in the log, T120) |
| `earlier_T1_T50/` | the brief, log and scripts of the chat before |

## Run it again
`bash restore.sh /some/empty/folder` lays the files out and rewrites the paths. Then in `sim/test`: `node t124_books.js 20 D,G,S; node t124_rules.js t124_books.json; node t125_score.js`.

## Not here, on purpose
- The raw ZL3b transliteration file: download from voynich.nu (`ZL3b-n.txt`, SHA-256 bf5b6d4ac1e3a51b1847a9c388318d609020441ccd56984c901c32b09beccafc). The page texts taken from it ARE here, because the scripts need them (`work/t119_*.json`, `sim/test/t121_ms.json`).
- Source texts of others (ReF v1.0.2, the Latin and German herbals, the 1487 Gart text). The log names each one. `scripts/t125_naibbe.py` needs the Latin ones; the texts it wrote are in `sim/test/t125_books.json.gz`.
- Greshko's Naibbe code and tables (his own repository) and the Quimpu writer (quimqu/voynich-scribe at 8f5c2c7615f9).
- Large texts that the scripts write again, and the full-size film (over GitHub's 100 MB limit).

Three chat remarks are paraphrased in this copy of the log; nothing else differs from the working copy. The keys were dealt by Claude and must not be used to read a Voynich page.
