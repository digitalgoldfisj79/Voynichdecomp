# Two-layer strand: Baseline v1 (frozen 25 December 2026)

**What it is.** This is the reference build that every later change is judged against: the T124 build (engine `../sim/build11/engine.js`, settings `settings.json`, tables `../work/t122_*_R4.json`). A scribe with one sheet per section and two dice writes German key words into vords, and fills the rest of each line with fillers that say nothing. Every note reads back. **Provisional:** no hand trial yet, no fresh-chat attack yet, and not yet re-derived in a later session.

**Where it stands** (all figures in `SCORECARD.csv`, each with its source):
- **Ed's Super Grammar, 25 checks:** the baseline holds 19. Real vords dealt out by place hold 12. The best Naibbe holds 6.
- **Greshko's own 42 measures,** distance from the same pages (lower is nearer): baseline 1.69 (SD 0.17), best Naibbe 3.03 (0.14), real vords by place 1.47 (0.14). Half of the manuscript against the other half: 0.53.
- **Five figures, whole book (manuscript / baseline):**
  - Entropy: 2.124 / 2.081
  - Zipf slope: 1.032 / 0.953
  - Near repeats: 7.0% / 6.6%
  - Length rhythm: 0.150 / 0.072
  - Line as a unit: 0.148 / 0.135
- **Nine sides kept out of all table counts:** CONNECT 0.128 (0.011) against the manuscript's 0.179. Real vords by place give 0.065.
- **Size:** 412 table entries a section at most. Naibbe has 414.

**Rules in words:** `RULES_FOR_THE_SCRIBE.md`.

**Gate for any change.** A change replaces this baseline only if, on sides not used to choose it, all six hold:
1. No held row of the 25 is lost.
2. The figure it aims at gains by 2 combined SD or more.
3. Greshko's 42-measure distance on the same pages is not worse by 2 SD.
4. Every note reads back.
5. No section has more than 414 entries.
6. It passes the golden rule: a scribe can do it with relative ease.

The change must be registered before it is run.

**Known gaps:**
- Length rhythm is half the manuscript's. It needs a front habit and an ending-to-front tie together, and no rule tried gives both (T127, T128).
- The same vord coming back two to five vords later is too rare.
- p over f at a paragraph's start is missing.
- Ed's sought and shunned pairs across a space are only partly there.
- On entropy and Zipf, real vords by place are nearer than the baseline.
- Only about one vord in three carries a note. One ending per content word does not lean like the manuscript's endings (T109).

**Out of date:** the simulator page, the hand-trial sheets, the two-pager and the film all use older rules.

**Rebuild and check it:** run `bash reproduce.sh /an/empty/folder`. It writes the 20 books again from the frozen files and compares every value with `SCORECARD.csv`. Run on 25 December 2026, it printed ALL SAME. Hashes of every frozen file: `SHA256SUMS.txt`. The frozen files are pinned by commit 9dfeb19712cb24837a0e2fcf31d256a04cd0d9ac on branch research/two-layer-20261225. GitHub refused a tag pushed from this session (HTTP 403), so there is no tag.
