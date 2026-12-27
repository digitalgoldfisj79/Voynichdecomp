# Zedel I development page: changes to make

Page: https://www.voynichworld.com/methods/zedel-development
Checked by Claude on 27 December 2026 against the frozen Baseline v1 files and the results log. Every figure in the page's tables is right. These are changes to the words around them.

## Must change

**1. The 42 measures are not a separate, independent test**

Before:
> On the separate 42-measure comparison adapted from Greshko's published work, the nine-section aggregate distance from the actual pages was 1.69 for Zedel I, 3.03 for the best refitted Naibbe and 1.47 for the simpler control. Lower is nearer.

After:
> The 42-measure comparison is not independent either. The measures come from a script by Gaskell and Bowern (2022), which Greshko also used, and earlier versions of Zedel had to pass them to go forward. The distance from the actual pages, nine sections together, was 1.69 for Zedel I, 3.03 for the best refitted Naibbe and 1.47 for the simpler control. Lower is nearer. Zedel I and the control are too close to separate: 0.22 apart, with a combined spread of 0.22.

Why: log T112 (the 42 measures were "a second gate" while settings were being chosen) and T126 ("not untouched ground").

**2. Say that a computer search chose some of the settings**

Add after the "From manuscript observations to a writing procedure" table:
> Not every setting came from reasoning about a scribe. On 24 December a computer search scored about 4,800 versions of an earlier build. The share of fillers, and which endings are fillers, were chosen because they fitted the manuscript.

Why: log T112, result. Without this, the opening line about "a computer fitted to statistics" reads as if no fitting was done.

**3. Say how little it carries**

Before:
> Zedel I records selected keywords and has fillers, so it has a much lower information burden.

After:
> Zedel I records selected keywords. Only about one written word in three carries one; the rest are fillers. That is about 1.8 bits a word, against about 6.1 for Naibbe.

Why: log T133. The share is 32% when the site's own code is run.

**4. The source texts**

Before:
> The keywords were taken from historical German comparison texts, not from alleged Voynich translations.

After:
> The keywords come mainly from historical German texts, not from alleged Voynich translations. One of the three Baths lists, on women's medicine, comes from a Middle Dutch Trotula (Bruges, ms. 593), with its words given in German.

Also add to the list of sources:
> Rosettes uses the Mainau Naturlehre and a 14th-century Book of Nature.

And in the table, "different experimental vocabularies" should note:
> Herbal A and Herbal B share one word list. Baths has three.

Why: the "books" field in the frozen tables (work/t122_*_R4.json).

## Small corrections

**5. The removed rules**

Before:
> Several rules were removed rather than retained merely because a score improved: copying a full word two to five back, always adding q before ok/ot after y, and longer joining cards.

After:
> Three rules were tried and dropped. Copying a full word from two to five back, and adding q before ok or ot after y on an even throw, both overshot the manuscript. A seven-line joining card scored a little better on neighbouring words but was too much for a scribe, so a two-line card replaced it.

Why: log T124. The q rule was never "always".

**6. The browser exhibit**

Before:
> The browser exhibit is a reimplementation of this baseline, not an evolving fit.

After:
> The browser exhibit runs the frozen writing and reading rules and tables unchanged. For its sample folios it picks keywords at random from the list, so they do not carry a passage.

Why: the scribe and reader code matches the frozen engine line for line, and all 5,754 table cells match.

**7. The 104 concepts**

Add after "not an invented cipher key or a reading of Voynich glyphs":
> Zedel I does not use the 104. Each section has its own list of up to 60 words from its source texts.

To check with Ed: the page says the 104 came from the Georgenberg herbal alone. Claude's record ties them to several herbals studied together on 20 December (Georgenberg dictionary, Dicta, Macer, Silvatico, Simon). This has not been settled.

**8. The name**

Before:
> The name Zedel I distinguishes the modern experiment from historical systems.

After:
> The name comes from the German fencing tradition of Johannes Liechtenauer. His zedel was a short text in verse that summed up the art for people already taught it. Its preface says it was written in hidden and secret words so that not everyone would understand it, and 15th-century masters wrote long glosses to explain it. Zedel I works on the same principle: brief notes that mean nothing without the sheet that explains them. The name describes our design. It is not evidence that the Voynich Manuscript is a text of this kind. The two are also obscure in different ways: Liechtenauer's verses are readable German whose meaning is hidden, while Zedel I hides the words themselves.

Why: Ed's reason for the name (27 December 2026). An earlier version of this file said "a slip of paper". That is where the word comes from, not why it was chosen.

Sources: Wiktenauer, "Zettel" (https://wiktenauer.com/wiki/Zettel), which gives "dye zedel der Ritterlichen kunst des fechtens" from Rome, Cod. 44.A.8, fol. 9v (1452), as probably the earliest use of the word for these verses; Wiktenauer, "Johannes Liechtenauer" (https://wiktenauer.com/wiki/Johannes_Liechtenauer).

## Leave as it is
All table figures, 19 / 6 / 12 of 25 checks, 1.69 / 3.03 / 1.47, five of nine sections, 412 / 3,550 / 414 entries, 14 of 41 in the 1,000-book test, the statement that no hand trial has been done, and the statement that this is not a decipherment.
