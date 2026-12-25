# One sheet v1: the cut-down version, frozen 25 December 2026

**Not the proof of concept.** That is `../baseline_v1`, a sheet for each section. One sheet was chosen to stay under Naibbe's 414 entries, a limit Claude set and Ed never asked for (T137).

One dice sheet for the whole book, 412 entries. Two dice. Word lists of up to 60 German words by section (Herbal A and B share one; Baths has three). The rules are Baseline v1's, unchanged (`RULES_PRINTED.md`). Nothing here is to be retuned.

- `tables/t134_ONE.json`: the sheet, twice: half 0 writes the half-0 sides and was counted on the others, half 1 the other way round. `tables/t134_ONE_SECTION.json`: the same sheet with each section's word list and page layout.
- `engine.js`, `settings.json`: the frozen engine and its settings (table paths in `settings.json` are the baseline's; here the tables are the ones in this folder).
- `t134_tables.py`, `t134_join.py`, `t134_books.js`: how the sheet was counted and the 20 books written (seeds 4000 to 4019). SHA-256 of the 20 books as compact JSON: `6ed15c6596652859e95aa18e37b77b57bb08288dd38832356522a360a8cd1b1b`.

## What it does (T134, T135)
- 17 of the 25 checks; the best Naibbe holds 6.
- 2.29 (SD 0.22) from the manuscript on Greshko's 42 measures; the best Naibbe 3.03 (0.14); nine sheets 1.69 (0.17); real vords dealt by place 1.47 (0.14).
- Every note reads back.

- **Fair test (T136), sixteen general measures no rule was written from:** beats Naibbe as published (9 wins, 3 losses) and with the A recipe (11, 3); undecided against Naibbe refitted section by section (7, 4). Real vords dealt by place do as well (6, 7).

## What may be claimed
On the habits its rules were written for, it is nearer the manuscript than every Naibbe tested. On general measures it is nearer than Naibbe as published and with the A recipe, undecided against the refit. It needs no more table entries. Whether it is as easy to write has not been shown. It carries far less text.

## Known faults, left in
- qokeey, qokeedy, qokain and or are too rare; okaiin, okar and otaiin too common.
- Different vords: about 5,100 against 7,554.
- With the order of vords shuffled it stands no nearer than Naibbe on the 42 measures.
- Level with refitted Naibbe in Herbal A on the 42 measures.
- Length rhythm about half what it should be; p over f at a paragraph start is missing; the same vord two to five back is too rare.
- Misses, as every Naibbe does, the different letters of paragraph first lines, the shorter vords of fuller lines, and most of what a vord tells about the next.
- About 1.67 look-ups a vord against 1.53. About a third of the vords carry a word, against every letter in Naibbe. Never timed by hand.
