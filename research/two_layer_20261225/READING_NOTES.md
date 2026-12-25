# Reading notes, fresh chat 2026-12-23 (survives compaction)
Read in full so far: brief (file 1), retraction list (file 2, 177 lines), claims and odds (file 3, 335 lines), log file 4 lines 178-737.
Scripts unpacked at /home/claude/handover_20261223/scripts_unzipped/scripts (411 files). Hash file 6: 301 lines, head only.

## Facts needed downstream (all UNVERIFIED, copied from the old log)
- VMS text base used: ZLZB from voynich_transcriptions_slim.json (Voynichdecomp repo). Herbal pages = f1-f57 excl f57v, plus f65-f66; 10,382 tokens. Later tests use ZL3b header fields for hand/language (T10).
- Glyph units (Ed, 18 Dec): ch, sh, benched gallows single units; not EVA characters.
- "Join" = information between last glyph of a vord and first glyph of the next vord, within a line, excess over shuffle. Herbal A 0.140 (counts ZL doubtful spaces; plain spaces 0.104); language B herbal 0.186 (27 pages).
- October record: space_edge_MI 0.19836 bits whole ZLZI paragraph text (raw, not excess).
- "Length pairing": how a vord's length goes with the length of the vord before (real 0.133 a chunk in classifier; T47: +0.181 herbal B, +0.084 herbal A).
- Log lines 738-1497 read in full (21 Dec: AGREE variants 9-12 and Phase 2 FALSIFIED Z -0.88; BUNDLE tests; blind level tests; size-matched bound; T-A/T-B; PLANT withdrawn). Split-learned XMI statistic moves 0.2 bits with split-training text: weakest link of 21 Dec.
- Next to read: 4775-5781 (23 Dec), then 1498-4774.
- Log lines 4775-5781 (all of 23 Dec, T34-T50) read in full.
## Definitions for the candidate cold test (claim 6, length pairing, T47; all figures UNVERIFIED until re-derived)
- Measure: lag-1 correlation of vord length in characters, reading order. Language B herbal (27 pages, 393 lines, 3,161 vords ZL): as written +0.181; vords shuffled inside each line +0.114 (SD 0.014) = 63% kept; lines shuffled inside page +0.152; vords shuffled inside page +0.034 (SD 0.017). Pairs inside line +0.170 (n 2,768); across line break +0.310 (n 366). Herbal A +0.084, inside-line keeps 41%.
- Line means: SD 0.801 vs 0.626 (SD 0.026) for random re-deal with counts kept = 6.7 SD (ratio 1.28). r(line mean length, vords in line) = -0.429 (345 lines of 3+ vords).
- Mean length by place: first 5.52, second 4.90, middle 4.89, last 4.61.
- 27 B-herbal pages by sheet (T41): f33,f40,f41,f43,f46,f48,f50,f55 (r+v, 16 pages); f26,f31,f34,f39 (r+v), f57r, f66 (r+v) (11 pages).
- Old chat judged the line-level part only against a COUNT template (random re-deal keeping vords per line). No width-fill null was run for T47, though T5 found exactly that defect in T4. Candidate attack.
- Other candidate attack: dependence on the transliterator's spaces (ZL doubtful spaces, Takahashi).
- Next to read: 1498-4774 (22 Dec).
- Log lines 1498-2597 read in full (21 Dec night T1-T3, 22 Dec T4-T7). Useful: T5 built a WIDTH dealer / "write until the line is full" writer because T4's count template was blind to line filling; width = sum of EVA letters of a line's vords. Slim ZLZB has no gap marks; ZL3b as parsed by Rozanova-Temerev code joined vords across <-> drawing gaps (defect); corrected parse treats <-> as a break.
- Next to read: 2598-4774.
- Log lines 2598-3687 read in full (22 Dec T8-T18 start). Useful for the test: ZL3b paragraph loci, '.' certain space, ',' doubtful space; doubtful spaces 7.5-9.1% of spaces. Page headers carry $H hand, $L language, $I illustration type. Language B herbal by header: hand 2 = 20 pages (2,351 vords), hand 3 = 6 pages (532), hand 5 = 6 pages (579); but the "27 language B herbal pages, 3,161 vords" came from the slim-file section map (T9: hands 2 and 5 pooled, hand-3 herbal pages left out). Line last break narrower; gap grows with vord length (T14). VoynichStats atlas has measured space widths.
- Next to read: 3688-4774.
- STOPPED READING at log line 3687: the remaining range 3688-4774 (T18 results to T33, 22 Dec afternoon and night) does not fit in this turn's context. It is known to me only through the retraction list (file 2) and the claims-and-odds file (file 3), both read in full. Say so in the report.
