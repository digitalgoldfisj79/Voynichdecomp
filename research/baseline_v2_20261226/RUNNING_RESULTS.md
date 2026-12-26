# Baseline v2 • 26 December 2026

## Retracted findings and limits

- The earlier Naibbe comparison omitted a competitor in its first section count. The corrected count was five. Today's v2 experiment compares two Baselines only.
- Recovering prepared note endings does not demonstrate that the source text survives. Historical use and ease by hand remain untested.
- Earlier rhythm findings on the joined card do not establish an improvement here. No v2 result supersedes v1.

## Decision

**Keep Claude’s Baseline v1 for the writing trial.** Candidate 22 missed the pooled target on the original runs. With aligned randomness it moved closer by 0.0363 distance units against a paired null SD of 0.0456. The evidence is too weak to claim a whole-book improvement. Pharmacy became a worse match in the aligned test, with a 0.2132 increase in distance against a null SD of 0.0724. The candidate also required more decisions about joining words.

### What changed

We used Claude’s T124 S engine directly. The same recipe exchanges up to four existing openings between the printed “after y” and “elsewhere” rows for each kind of ending. It favours longer openings and particular initial letters after y. The combined inventory, setup instructions, note strips, line and paragraph opening rows, overrides and reader stay unchanged. The elsewhere row also supplies page-specific openings, so the treatment can affect later words indirectly. No new lookup or choice was introduced.

The plan was recorded before scoring, the candidate frozen before evaluation, and no validation result fed back into its design. Selection used six starts on half 0 and 48 alternatives plus v1. The development score used judgmental weights. It penalised throws, writing and some other costs but omitted closing decisions from the penalty. It also summarised the avoided pairs as a group. Both omissions mattered in validation. The manuscript, earlier tests and underlying tables were already known. The other half and reserved sides are checks on transfer within these materials. They cannot supply independent historical evidence.

## Did it improve all nine sections?

Each number below is the reduction in mean distance across 42 standardised measures, followed by its paired null SD. Positive favours v2. The replay uses the original ten starts. The second test uses twenty fresh starts, matching random choices by page, position, attempt and event so that a retry cannot shift the whole subsequent sequence. Both use the original nine-section audit target. The pooled distance and the average of nine distances answer different questions.

| Scope | Replay gain | Null SD | Matched gain | Null SD |
|---|---:|---:|---:|---:|
| Whole book | −0.0061 | 0.0567 | +0.0363 | 0.0456 |
| Equal section average | +0.0791 | 0.0379 | +0.0364 | 0.0276 |
| Other half | +0.0697 | 0.0692 | +0.0772 | 0.0333 |
| Herbal A | +0.0971 | 0.0936 | +0.1531 | 0.0445 |
| Herbal B | −0.0959 | 0.1391 | +0.1164 | 0.0552 |
| Astronomy | +0.3436 | 0.1354 | +0.1359 | 0.0760 |
| Text and marginalia | +0.1209 | 0.1751 | +0.0509 | 0.0764 |
| Zodiac | +0.1353 | 0.2173 | −0.1002 | 0.1133 |
| Baths | −0.1069 | 0.1397 | −0.0697 | 0.0434 |
| Rosettes | +0.1244 | 0.1531 | +0.0267 | 0.0611 |
| Pharmacy | −0.0285 | 0.1396 | −0.2132 | 0.0724 |
| Stars | +0.1217 | 0.0817 | +0.2278 | 0.0775 |

Each test favoured v2 in six sections, 1.5 above the swap expectation with null SD 1.35 in replay and 1.63 when matched. Flipping whole books together across sections gives one-sided probabilities of 0.239 and 0.275. Treat the section results as descriptive. None met the older threshold of two combined run SD. That threshold judges separation of individual books and is more demanding than estimating a mean. The conclusion also holds under the less demanding rule.

Removing Stars leaves a matched section gain of 0.0125 with null SD 0.0258. Swapping sections individually instead of books gives the matched average gain of 0.0364 a null SD of 0.0460. The separate published EVA Basic target yields a pooled matched gain of 0.0219 with null SD 0.0257. Removing word-length autocorrelation from the original replay changes the pooled gain to −0.0415 with null SD 0.0603. Complete omissions and seed bounds are in the archive.

## What did the table change buy?

Matched runs, pooled over the book. The last two columns compare mean absolute errors across runs. Averages can differ slightly from errors calculated from the displayed means.

| Measure | Manuscript | v1 | v2 | Error reduction | Null SD |
|---|---:|---:|---:|---:|---:|
| Avoided pairs relative to chance | 0.7824 | 0.9514 | 0.7574 | +0.1441 | 0.0324 |
| Sought pairs relative to chance | 1.3651 | 1.1750 | 1.3906 | +0.1646 | 0.0369 |
| Individual avoided pair error | 0 | 0.1718 | 0.2051 | −0.0333 | 0.0084 |
| Rhythm in EVA characters | 0.1499 | 0.0691 | 0.0739 | +0.00474 | 0.00162 |
| Rhythm in merged glyphs | 0.1398 | 0.0317 | 0.0292 | −0.00245 | 0.00136 |
| Immediate repeat fraction | 0.00826 | 0.00599 | 0.00574 | −0.00025 | 0.00009 |

The aggregate allows errors in opposite directions to cancel. We computed each pair's observed count relative to its exact expected count after shuffling words within lines. Taking separate absolute errors first exposes the mismatch. For example, dy followed by k improved by 0.262 with null SD 0.060, while ky followed by q worsened by 0.281 with null SD 0.066. The individual error also rose with fixed manuscript weights by 0.0410 with null SD 0.0099 and on the nine reserved sides by 0.0573 with null SD 0.0175. The reserve covers only four sections.

In a diagnostic control, moving openings by length alone reduced individual pair error by 0.0161 with null SD 0.0040 but worsened merged rhythm by 0.00435 with null SD 0.00155. Using only boundary preferences worsened pair error by 0.1430 with null SD 0.0322. The random exchange and concentration controls are included in the focus tables. The random control allows repeated cells. No control was promoted or retuned.

The original 25 grammar checks yielded a net gain of one with null SD 1.32 in replay and two with null SD 1.10 when matched. Both aggregate pair checks crossed into the passing range. The line-opening check for ch or sh under q slipped just below threshold in replay and both versions missed it when matched. The replay thus failed the literal no-loss condition, although this particular crossing is unstable. Of the separate 16 checks, the original decision rule favoured v2 on next word (+0.00966, null SD 0.00316) and v1 on surprise (−0.02859, 0.00943), letter+3 (−0.01556, 0.00542) and known words (−0.00852, 0.00285).

## Would it be harder to write?

| Per 100 recovered notes, matched | v1 | v2 | Change in work | Null SD |
|---|---:|---:|---:|---:|
| Pair-of-dice throws including retries | 718.98 | 717.29 | −1.68 | 0.46 |
| Opening retries, included above | 26.54 | 25.23 | −1.31 | 0.31 |
| Decisions on joining | 34.75 | 38.47 | +3.72 | 0.84 |
| Joins made | 23.19 | 25.60 | +2.42 | 0.54 |
| Merged glyphs written | 1464.02 | 1441.39 | −22.64 | 5.09 |

The extra decisions also appear per 100 output words (+1.28, null SD 0.29). They increased in every section in the matched runs. The same rules can ask more of the writer. No defensible conversion from these counts to seconds, fatigue or mistakes exists yet. All consumed notes passed automatic readback. We have kept the v1 human trial intact.

## Audit notes

The full replay reproduced v1 word for word. The accelerated scorer agreed with the archived reference on one whole book and its Text and Stars sections to within 0.000000001. Each paired null SD for a mean is the square root of the sum of squared differences divided by the number of pairs. The 25-check totals use paired swaps and recompute pass flags. Simulation variation excludes uncertainty about the transcription, historical process and choice of measurements. The no-extra-work decision is conservative, since we have no times for the individual actions.

[Reproduction and data definitions](README.md) · [Original plan](PLAN.md) · [Candidate freeze](FREEZE.md)
