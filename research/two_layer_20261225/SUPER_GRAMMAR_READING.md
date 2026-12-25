# READING NOTES, SUPER GRAMMAR (asked for by Ed, 25 Dec 06:44). Notes made as each piece is finished.
## Read in full so far
- All 142 claims (statement and bound), all 13 theorems, 19 forbidden pairs. v03 release, v03.1, v03.2, v04 Currier layer, gallows, operator library, house controller, SG1.1.
- Master Rule Compression: programme, phase 1, member closure, H3 audit; crib sheet and its stress test; FORM and repertoire audit; selection phase 1; start selector (3 papers); selector tournaments (3); innovation (2); lag 2 (3); line activation; latent line state; single upstream state; boundary reset; packet; simple rules (Nov).
## THE RULES, as Ed's grammar states them
R1 SELECT: draw from the section's repertoire; lean to families already used on this page (0.248 bits/event, 6.3 SD, 49/49 bifolia) and in the paragraph; opening class used in the last six vords x1.25 to 1.5; recent exact form reused, weight 1 / .35 / .15 for 1-5 / 6-16 / 17-64 back (0.016 bits, 3.8 SD). No page codebook (deleted, SGT04). No two-back copying rule, no line-fatigue rule. The opener's house carries a weak bias over the rest of the line (7.5 SD, 0.003 bits).
R2 FORM: order 2 inside the vord. 19 pairs never occur (n only after i; no two tall signs together; no m, l, r after a tall sign; ci, dh, lh). q favours k over t. The number of i sets what closes them. y locks after ed, eed. 32 pieces, 12 classes, about 106 allowed steps cover 98% of vords and 90% of unseen types.
R3 CONNECT: last sign of a vord leans on the first sign of the next, across a space, NOT across a line break (none detectable there). Small extra from the previous vord's first sign, last two signs and length (0.007 bits, 3.8 SD).
R4 LINE_ENTRY: houses q t / d o / ch sh / s y. Same house as the line above x0.667; after q, ch sh x2.02; after y, d o x2.02. Not between paragraphs. Member inside the house left to FORM.
Paragraph start: t over k, p over f. A line start and a line end have their own openings and closings (SG04).
Realisation: Xy against Xdy by Currier language; d before final y in B; m for r at the end (SUB:m>r:FINAL).
Token length rhythm (SG35): "a real surface target", cause not identified. This is my autocorrelation figure.
## Read in full, second batch: XD1 closeout; f81r audit; vertical opener (3); wheel (2); generalisation suite; simplicity suite; cold review; line entry phases 2 to 10; SG69-76, 78-80, 82-84, 86-89, 94, 97, 104, 110; Currier-89 stop; root and edit-distance audit.
### Rules made exact
- Line place is INITIAL / MEDIAL / FINAL (three rows are enough once the base is known; finer place bears on which vord, 44.7 SD). The same base takes different openings and closings at line start, middle and end (22.3 SD). So a row for the LAST vord is Ed's rule, not an option.
- CONNECT is ONE table: last sign of the vord before x first sign of this one (SG95 K), +0.08 to 0.09 bits/vord, 10.8 to 11.6 SD held out, same table everywhere in the line, SWITCHED OFF at a line start. One vord back only: lag 2 to 4 nothing. Seven signs carry it: d l o r s y + other.
- It cannot be faked by base + place alone (40.8 SD left over) and must not be too strict: exact pairs overshoot (SG79, SG80). So it is a leaning, not a law.
- Repeats: next-door repeat neither shunned nor sought (0.47 SD); two back is enriched x1.22 (4.2 SD); lag bands 1 / 2 / 3-5 / 6-12; page bands 1-5 / 6-16 / 17-64.
- Paragraph: first line's opener has its own table (p, t, k, f). First step (line 1 to 2) has its own regime. Opener state resets at a paragraph.
- Line lengths carry on from line to line (18 SD): ordinary layout; we copy the real lengths so this is given free.
- d q y wheel: real but small beyond the paragraph regime; d q y is 13th of 165 triples. Use the houses instead.
- Do not add: hidden line state, class-specific tables, margin pressure, two-back copying, a page codebook, a wheel.
## Read in full, third batch: Super Grammar 1.0 (all 200,375 characters), v0.1 (all 109,588), and the rule tables: 33 line-place rules, 46 pair-across-space rules kept, 243 openings and 168 endings kept, 34 pair bans, 2 line-break pairs, 18 retractions, all extensions (summaries).
## NOT read: SG77, 81, 85, 112, 113, 117, 120-124 (source and role tests, summaries only), the pre-registrations, the SG1.1 residual and page-subset programmes, the 562 letter runs and 107 frequent vords one by one.
### Rules made exact (from the tables)
- Line start: p t y d f s up; ch/sh, a, o, l, r down. First vord closes more in r, o, n, less in y, m. Line end: opens more in d a l r, less in q s p t y; closes in m, g, d; less in l r o.
- Across a space, beyond single signs: after y: q (dy|q +210), ok, ot, up; ol, or, sh, l, k (after dy) down. After l r s n: ol/or/al up; ok ot down. n|sh, r|sh, l|ch, r|ch up. o|ch down.
- Across a line break: only m then p is avoided.
- Closure test: single biggest gain is inside the vord; then the stock of vords; then page and local memory (0.089 bits); CONNECT 0.047; exact reuse 0.006. Line place adds nothing extra once the rest is in.
## Read in full, fourth batch (25 Dec): all remaining rule tables (68 one-sign and 423 two-sign pairs across a space, 562 letter runs, 107 frequent vords, 26 signs, 19 rare edges, 77 banned pairs, 232 paragraph cells, 30 split-sign pairs); the October raw-sign documents (next vord, whole vord, realisation, joint forward test, ED1-3 programme, rare vords x2, junction bridge); page-subset, rank, occupancy closeouts; direct-reading plan and result; control audit; charm; SG77, 81, 85, 112, 113, 117, 120-124.
## STILL NOT READ: pre-registration-only files, the ten SG1.1 residual files, the Ninja package, Quimqu's RULES.md, the code itself.
### What it adds for a build
- **Choosing a vord:** commonest first, by section (6.80 to 6.57 bits); a vord seen in the last six gets x2 to x3 in the same line; then last sign to first sign, worth 0.189 bits, the biggest thing after section. Pair memory of whole vords 0.009: nothing.
- CONNECT also governs vords seen nowhere else (24 SD): it acts on the front, not on a stock of vords.
- No copy-and-change rule, no page palette of whole vords (overshoots repeats, 22 to 32 SD).
- **HIS OWN JOINT TEST FAILED (3 Oct):** rules fitted one by one and put together gave a tie across the space of 0.095 bits against 0.202, 2,161 too many different vords, vords 0.44 signs off in length. So "all the rules are there" is not the same as "together they make a page".
