# Baseline v2 • Candidate 81 • 26 December 2026

## Retractions and limits

Equal printed counts do not imply equal counts in the writing. The pooled improvement in avoided pairs cannot be extended to all sections. Earlier aggregate pair results and the corrected section count in the historical Naibbe comparison remain subject to their original caveats. No evidence of improved human writing time, historical use or full-text recovery is claimed.

## Decision

**Keep Baseline v1 for the human trial.** Candidate 81 recovered part of each vocabulary loss and kept the joining constraint. It gave up some of 53's rhythm in EVA characters. The merged-glyph sequence of lengths was preserved exactly. No existing branch was replaced.

Each cell retains an opening from the same printed sheet. The rearrangement changes positions and preserves the number of occurrences of every opening including blanks. The full writing procedure is unchanged. There is no extra decision to make.

### Vocabulary recovery

These are mean absolute errors against the manuscript in 12 fresh paired simulations. A positive reduction favours 81. The last two columns measure how much error is still left above v1.

| Check | v1 | 53 | 81 | Reduction from 53 | Null SD | Excess over v1 | Null SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Letter sequence surprise | 0.00632 | 0.02852 | 0.01199 | 0.01653 | 0.00482 | 0.00568 | 0.00227 |
| Words known from the opposite half | 0.01760 | 0.03295 | 0.02007 | 0.01288 | 0.00373 | 0.00247 | 0.00075 |
| Word concentration across 32 spans | 0.13202 | 0.15881 | 0.13688 | 0.02193 | 0.00648 | 0.00486 | 0.00158 |

The older test requiring a manuscript unit and two combined run SD favoured 81 over 53 on known words and concentration. It did not distinguish surprise. No vocabulary loss against v1 crossed that stricter threshold. That is insufficient to establish parity. The raw differences above miss the literal recovery gate.

### Rhythm and avoided pairs

Against 53, the average individual pair error dropped by 0.01229 with paired null SD 0.00465 in fresh books and 0.00968 with null SD 0.00369 in the replay. The fresh gain was 0.01064 with null SD 0.00419 using fixed manuscript weights and 0.01234 with null SD 0.00432 using equal weights. Removing ey followed by sh left a smaller fixed-weight gain of 0.00646 with null SD 0.00359. On nine reserved sides the gain was −0.00285 with null SD 0.00651. All sides had been studied previously.

Only Rosettes, Pharmacy and Stars improved on 53’s pair error in both sets of complete books. The count of three is 1.5 below the paired swap expectation with null SD 1.16 on fresh starts. Giving every section equal weight changed the fresh gain to −0.00189 with null SD 0.00175.

EVA correlation fell by 0.00424 relative to 53 with null SD 0.00130 in fresh books and by 0.00403 with null SD 0.00113 in replay. The fresh gain over v1 was only 0.00095 with null SD 0.00061. The target was 0.14993 and 81 reached 0.07093. The observed rhythm is still far from the manuscript.

### The frequency constraint

The printed counts match v1 exactly in both halves of every section. In fresh output the total variation distance between 81's visible opening frequencies and v1's was 3.11 percentage points with paired sign-swap SD 0.90 points for the nonnegative distance. This is a descriptive size, since a distance from v1 cannot be negative. The fixed card did not meet a literal output-count constraint. The change was 3.13 points smaller than 53's distance from v1 with null SD 0.91 points.

When we instead retained 53's printed counts and applied the same ordering rule, pair error rose by 0.06021 with null SD 0.01789 relative to 53. EVA changed by +0.00032 with null SD 0.00023. We therefore tested exact realised counts separately on both inventories. Those diagnostics can only exchange slots with equal use after excluding copies and hidden joined components. They depend on advance knowledge of the rolls.

With exact v1 output counts, 0.205% of written words changed with descriptive sign-swap SD 0.062 percentage points. The fresh 17-pair advantage over 53 disappeared, with error increasing by 0.04811 and null SD 0.01431. Keeping 53's output counts exactly changed only 0.048% of words with descriptive sign-swap SD 0.017 points. There was negligible vocabulary recovery. The gain on known words was 0.000002 with null SD 0.000011. These controls were too restricted to test large rearrangements. They establish no impossibility result.

### All nine sections

Fresh reductions in 42-measure distance compare 81 with v1. The other columns compare the 17-pair profile with 53. Positive is closer to the manuscript.

| Section | 42 gain vs v1 | Null SD | Pair gain vs 53 | Null SD |
|---|---:|---:|---:|---:|
| Herbal A | +0.0322 | 0.0177 | −0.0245 | 0.0079 |
| Herbal B | −0.0298 | 0.0549 | −0.0030 | 0.0063 |
| Astronomy | +0.0125 | 0.0264 | −0.0205 | 0.0103 |
| Text and marginalia | −0.0667 | 0.0416 | −0.0313 | 0.0133 |
| Zodiac | +0.0005 | 0.0970 | −0.0351 | 0.0133 |
| Baths | +0.0282 | 0.0123 | −0.0087 | 0.0071 |
| Rosettes | +0.0264 | 0.0318 | +0.0583 | 0.0188 |
| Pharmacy | +0.0557 | 0.0408 | +0.0124 | 0.0086 |
| Stars | −0.1095 | 0.0548 | +0.0355 | 0.0108 |

The whole-book 42-measure gain over v1 was 0.00768 with null SD 0.03176 on fresh starts and 0.01187 with null SD 0.02479 on replay. The fresh equal-section gain was −0.00560 with null SD 0.01727. Six sections came closer in fresh books, 1.5 above the swap expectation with null SD 1.71. Five came closer in replay, 0.5 above with null SD 1.50.

The replay also showed gains over 53 on surprise of 0.01686 with null SD 0.00430, known words of 0.01285 with null SD 0.00322 and parts of 0.01926 with null SD 0.00487. It retained residual errors above v1 on all three. Candidate 81 matched v1's 19 grammar passes in fresh books and replay, difference zero with swap SD zero. It recovered 53's lost k versus t check after qo and o, a one-check gain with swap SD 0.58 on fresh books. The threshold is sensitive to the sample.

All 121,057 joining opportunities matched v1 across the test streams, difference zero with null SD zero. The merged-glyph lengths matched word for word in the complete books. Automatic readback succeeded. These checks cannot establish writing time, fatigue or copying errors by hand. The v1 trial is untouched.

[Plan](PLAN.md) · [Reproduction and definitions](README.md) · [Frozen rows](rows.json)
