# Baseline v1: what the scribe does

Frozen 25 December 2026. Every rule here is in `../sim/build11/engine.js` with the settings in `settings.json`, and nothing else is. Where these words and the code differ, the code is what was scored. Provisional: nobody has worked it by hand yet.

## On the desk, one sheet for each section
- A **strip** of up to 60 German words, each with an ending. Fewer in Text and Marginalia (42), Zodiac (44) and Baths (56).
- Ten **filler endings**, which say nothing.
- A **filler table**: four rows of 12 cells.
- A **fronts table**: four rows. Each row has four blocks, one for each kind of ending (an ending starting a, e, o or y). Each block has 18 cells.
- Six **bare vords**.
- In all 412 entries or fewer. Naibbe has 414.
- Two dice, one **light** and one **dark**. "Light die first, then dark" whenever a cell is read.

The four rows are chosen by place: **first vord of a paragraph**, **first vord of a line**, **after a vord ending in y**, and **anywhere else**.

## At the top of each page
1. **Three fillers of the page's own.** Throw three times. Light die odd: the first six cells of the "after y" filler row; even: the last six. The dark die picks the cell. A dash means take the first cell that is not a dash.
2. **A front of the page's own for each kind of ending** (a, e, o, y). Throw for each, again if the dice make 7, and read the "anywhere else" fronts row.

## For each vord
**First throw: what comes next.** Read the light die.
- **5 or 6:** the next note. Its ending is on the strip. On the line's last vord (in a line of three or more), or when the notes run out, 5 counts as 4 and 6 as 3.
- **4:** a filler from the first six cells of this place's filler row. The dark die picks the cell.
- **3:** the same, from the last six cells.
- **2:** the ending of the vord above, in the same place in the line above, if that is a filler; otherwise as 4. At a paragraph's start, as 4.
- **1:** one of the page's three fillers. The dark die picks it: 1 or 2 the first, 3 or 4 the second, 5 or 6 the third. At a paragraph's start, as 3.
- **A dash** in the filler table means a bare vord. The dark die of the second throw picks one of the six.

**Second throw: the front.** Read this place's row, in the block for the ending's kind. The light die picks the third of the block (1 or 2, 3 or 4, 5 or 6), the dark die the cell. A dash means no front. Then:
1. **On a 7:** the page's own front for that kind. At a paragraph's start, and on the first and the last vord of any line, turn the dark die over instead (6 for 1, 5 for 2, and so on) and read that cell.
2. **On a double, from the second vord of a line on:** the front of the vord just written, unless that writes the same vord twice.
3. **The line's last vord:** if its ending finishes in r and the dark die shows 1 to 4, write m for that r.
4. **First vord of a line, not of a paragraph** (two looks at the vord above):
   - **Light die 1:** open with what the vord above calls for. Under q: ch on an odd dark die, sh on even. Under y: d on odd, ok on even, but never d before an ending in e or o. Under d, o, ch or sh: qok on odd, qot on even. Under anything else: no change.
   - **Same house:** if the front opens in the same house as the vord above, and the dark die is even, throw for the front once more. The houses are q and t; d and o; ch and sh; s and y.
   - **q out of place:** if the front opens with q, the vord above does not open with d, o, ch, sh or s, and the dark die is even, throw for the front once more. This is not done if the same-house rule has already given a second throw.
5. **Inside the line** (one look at the last sign written):
   - **After r or s,** an ending that starts with a stands bare (no front) when the light die shows 1 to 3.
   - **Otherwise, the two-line card.** After y, l or n, do not open with a. After r or s, do not open with q, d, or a bare k, t, p or f. If the front does that, throw for it once more and take what comes.
   - A second throw is read the same way. If its dice make 7, turn the dark die over.

**Closing up.** Two vords are written as one, two times in three; in the tests this is decided at random. All four conditions must hold:
- The joined vord is seven glyphs or fewer.
- It is not the first two vords of a paragraph.
- It never makes three in one.
- Neither vord is a line-end vord that closed in m.

The two vords must also be one of these two pairs:
- A vord opening with a bench or tall sign, after a short filler of one to four glyphs that ends in o, l, r or y.
- A filler of five glyphs or fewer, after a vord whose ending finishes in l or r, where the joined vord still reads back to the same two endings.

## To read it
Take each vord in turn. Find the last bench or tall sign (ch, sh, ckh, cth, cph, cfh, k, t, p, f). The ending starts at the next a, o, e or y, and stops at the first l, r, n, m, s, y or g. If the ending is on the strip, it is that word. If it is a filler, or there is no ending, it says nothing. A closed-up vord is read twice: what is left after the first ending is read the same way. **The last vord of a line of three or more is always a filler.**

## Not in the baseline (tried and dropped; see the log)
- Writing a whole vord again from two to five back (T124).
- q before ok or ot after every y (T124).
- The seven-line join card (T124).
- A row for the line's last vord (T122).
- The length-rhythm rules (T127).
- Fronts rows chosen by the last ending (T128).
