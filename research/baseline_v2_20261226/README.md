# Baseline v2 experiment

[Decision and section results](RUNNING_RESULTS.md) · [Plan](PLAN.md) · [Frozen specification](FREEZE.md)

Baseline v1 remains the reference. This branch tests a new printing of its tables. No new instruction goes on the scribe's sheet. The candidate failed the promotion test.

## Reproduction

Use the private Baseline_v2.zip, which contains the inputs, original reference measurements, candidate, checkpoints, report and result tables. Alternatively place this directory as `branch/` beside `common.py` in the extracted Voynich_Nine_Audit.zip. The repository alone lacks the private audit inputs. No source books are required. Only use trusted pickle files.

1. On Linux use Python 3.12, NumPy 2.3.5, SciPy 1.17, Node 24, GCC, Python headers and Bash. From the private ZIP root verify the untouched distribution with `sha256sum --quiet -c SHA256SUMS`.
2. In a working copy run `bash branch/replay.sh` then `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python branch/votes.py`. The first script checks the frozen reference and recipe, simulates all trials, exports the rows and verifies them again. It checks v1 against the original ten books word for word. Each simulation checks every consumed note. The second script enumerates all paired swaps for the count of sections won.
3. For a fresh rescore, first move the cached candidate and matched-run score pickles out of results. Their names start with m42_, f16_ or g25_ followed by candidate_, syncold_ or syncv2_. Keep the original baseline and manuscript checkpoints. For a quick audit use `PYTHONPATH=. python branch/verify.py` on the supplied ZIP without running the experiments.

## Files

- `printed_rows.json` contains only changed rows, by section and half, as read by the engine after resolving defaults. A dash is the empty front. Apply in memory after resolving defaults. Editing raw table cells before fallback resolution can change other rows. The function adjust in trial.js implements the scored version.
- `results/v2_full_42.csv` and `results/v2_sync_42.csv` give distances. The bounds tables include the separate published target and omissions. The components tables report squared standardized contributions.
- The focus and avoided tables show raw means as before and after. Old and candidate are mean absolute errors. Profile uses each simulated book's expected counts as weights and the sensitivity tables test two other choices.
- Work tables count events per 100 recovered notes except notes (the full count) and g_per_word (glyphs per 100 output words). A throw uses a pair of dice. The second count covers retries for an opening. A close is a decision, joined counts completed joins. Counts overlap. Do not add them into a time estimate.
- Positive gain means a reduction in the quantity being compared. A decrease in the number of notes is not a labour saving. Signal uses twice the paired sign-swap SD. Strict uses twice the combined book SD. The 16-check votes additionally require the original manuscript unit. The 25-check pass flags use the original thresholds, including their own line shuffle.
- Pickle checkpoints use atomic replacement. The private bundle preserves the reference books, simulated full books, validation summaries, controls and all scored results.
