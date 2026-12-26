# Reproducing the redistribution test

[Result and decision](RUNNING_RESULTS.md) · [Pre-test plan](PLAN.md) · [Frozen candidate](lock.json)

The updated private archive includes the earlier trials, controls, scripts and result files. GitHub's redistribution directory corresponds to balance in the private archive. The repository alone lacks the private inputs. Only load trusted pickle files.

## Quick verification

On Linux, from the private ZIP root, first run `sha256sum --quiet -c SHA256SUMS`. With Python 3.12, NumPy 2.3.5 and Node 24 run the following in a working copy.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python balance/statsB.py all
python balance/check.py
python balance/bounds.py
python balance/sections.py
```

For a full run use Bash, GCC, Python headers and SciPy 1.17 as well. Run `bash balance/replay.sh` in a separate copy. Simulation replays all trials. It reuses cached metrics. To regenerate those too, first move aside results/bfit*.pkl and files in results with prefix m42_, f16_ or g25_ followed by baseB, priorB, newB, repB or equal53eq. Leave previous reference runs in place. The checkpoints use atomic replacement.

## Procedure

The printed cards are applied after resolving defaults. The generator, reader, word lists, dice, line and paragraph opens and event stream are unchanged. The rule scores pairs of interchangeable fronts, then swaps disjoint pairs between the internal rows. Exploratory variants also alter ending-group preferences and allow additional exchanges with matching prefix flags. One recipe is used across the manuscript. See table.js for the complete grid. The rule uses letters and context during table preparation, with no new instruction at writing time.

There were 48 initial recipes, 24 ending-group variants and 12 further variants after seeing development scores, plus the two references. Development used four aligned starts 92300–92303 on half 0. Alternate pages within that half supplied vocabulary references. The objective used the three absolute vocabulary errors scaled by the original 16-measure units. It favoured recipes retaining both 53 targets and otherwise penalised shortfalls in 17-pair error and EVA rhythm. These are chosen weights. No recipe met both development thresholds. The first minimum was 81. The original scripts and hashes preserve that choice.

Prior work used both manuscript halves. The fresh random seeds are new, but the pages are familiar. The paired SD of a mean is the Euclidean norm of the book differences divided by the number of books. It describes simulation noise only. Section win counts enumerate every whole-book sign flip. The 25-check null uses sampled swaps and the original rule thresholds. A zero paired SD for an exact invariant is a degenerate comparison.

## Reading the files

- In results, newB is the twelve fresh starts, repB the sixteen replay starts, resB the twelve reserve starts. ref is Baseline v1, first is 53, next is 81. Positive gain is lower error or lower count.
- bal_print.csv gives the individual cells. The row files in balance/rows.json can be read independently. bal_*_audit.csv and the bal_log pickles record matching events and the opening histograms. The visible opening is the front supplied for the first component of an output word. The all count includes joined components. Empty fronts are included. Distribution shifts use half the sum of absolute count differences divided by the number of openings.
- bal_*_focus.csv contains the profile, fixed and uniform weights on 17 pair errors, both rhythm measures and relative work. Profile weights by each simulated book's within-line expected counts. Fixed uses manuscript weights. The spare sections can have zero exposures. The inherited profile routine omits undefined manuscript targets, gives unobserved simulated exposures zero profile weight and uses zero for their ratio in the two alternative diagnostics. bal_*_per.csv and bal_*_omit.csv give each pair and each omission. bal_sections.csv and bal_bounds.csv cover equal-section comparisons.
- bal_*_16.csv includes original vocabulary checks, absolute error and the older vote with both a manuscript unit and two combined run SD. The parts measure is the association between words and 32 equal spans after subtracting a shuffled control. The known-word and letter-chain references come from the opposite manuscript half. v2_newBref and v2_newBfirst files cover the 42-measure distances and inherited grammar against v1 and 53 respectively. The replay uses the same naming pattern.
- sham is a random legal swap control with a directional-card limit on the number of swaps. Its actual changed cells need not match. from53 uses the same algorithm on 53's inventory. oracle and equal53eq are diagnostics using observed slot traffic from v1 and 53 respectively. Only equal positive exposures can be swapped. Cells involved in a copy or used as a second joined component are blocked conservatively. These diagnostics need the rolls in advance and are unsuitable as fixed cards. The extra 53 diagnostic was added after the v1 diagnostic, without reselection. bal_words.csv quantifies their reach and bal_strict53.csv gives their consequences.
