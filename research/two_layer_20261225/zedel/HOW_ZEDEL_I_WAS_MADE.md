# How Zedel I was made: a reconstruction from the logs

Dec 30, 2026 · Ed Bozzard and Claude

## The short answer

Zedel I is what was left standing after a run of logged tests between 21 and 25 December 2026. It did not grow smoothly out of the 104 herbal concepts.

- **The 104 came from a real herbal, but the number is ours.** ChatGPT wrote 112 topic categories from the red margin notes of a Tyrolean manuscript of 1418 to 1432. It cut them to 77, the smallest list that kept 90% of the topic links in four collections, then added 27 more.
- **The 104 is not in Zedel I.** It was dropped on 24 December. Zedel I uses strips of up to 60 German words, a different one for each kind of section.
- **Ed’s founding ideas** were a closed list written in signs, two layers with only one of them saying anything, and rules a scribe could follow with ease.
- **Claude’s mechanism** grew from a sketch on 22 December: the ending of a vord says something, the front does not. The two tables and two dice followed on the 23rd. Fillers were found by search on the 24th.
- **The line rules came last,** on 25 December, from Ed’s Super Grammar, after he pointed out that Claude had not read it.
- **Two of its foundations go against our own tests.** The manuscript’s endings do not behave like content words, and padding with a few even fillers had been falsified minutes before fillers were built in.
- **Ed’s original form of the idea,** several concept glyphs combining into one vord, was never built in that form.

Zedel I shows that rules short enough to print on a few sheets can write readable notes in text that shares many of the manuscript’s habits. Nobody has yet worked it by hand. It is no evidence that the manuscript was made this way.

## Evidence used, and what could not be recovered

Citations give a log and a line number. **A 3610** is line 3610 of the first log (21 to 23 December). **B 1936** is line 1936 of the second (23 to 27 December). Both files are on GitHub and the line numbers match.

| Source | What it is | How far it was read for this account |
| --- | --- | --- |
| Log A, 5,781 lines | Running log of the first chat, T1 to T50 | The sections on the 104, the word keys, the two layers, the design brief, all the notations, the desk version and the classifier. The ink, pen-dip and space-width sections were read by heading only |
| Log B, 2,977 lines | Running log of the second chat, T51 to T148 | The retraction list and every design entry from T55 to T129, in slices, with the longest lines cut short |
| ChatGPT’s reports of 20 December | Herbal_capacity, Herbal_roles, Herbal_92_test, Herbal_bundles, Herbal_selection, Georgenberg_retention and two Georgenberg_Vocabulary pages | Read in full as text. The replay archives were not re-run |
| The tagged herbals, historical.json | Five texts with their concept tags | Entry counts and tag list recounted |
| The first chat | 209 turns | Opening turns, turns 29 to 33, and passages found by search. Not read through |
| Frozen files | Rules, settings and scorecard of 25 December | Rules and description in full |

**Not recovered.** Ed’s conversations with ChatGPT before 21 December are outside what Claude can open. They would show who suggested each step from 112 categories to 104. No single file defining the 104 was found either; Claude rebuilt the list on 21 December from two CSV files (A 180 to 190).

The logs were written as the work went on, and times come from the system clock. They were written by Claude, so they record Claude’s view of each step. Ed’s words are quoted where the log or the chat holds them.

## Where the 104 came from (to 20 December)

**The 104 is a modern list. Its medical core started in one manuscript and was cut to size using four collections.** The manuscript is St Georgenberg-Fiecht Hs. 150, a medical miscellany copied in Tyrol between 1418 and 1432. Its herbal, the *Macer* in verse, has red notes in the margins naming what each plant is for.

The list was built in five steps, all in ChatGPT’s reports of 20 December.

| Size | What was done | What the report says about it |
| --- | --- | --- |
| 112 | Medical topic categories written from the red notes: 906 red fields over 68 chapters. One category, thirst, never occurs in them | “The medical categories were developed from the same Georgenberg notes” (Georgenberg_Vocabulary) |
| 77 | The smallest shared list that keeps at least 90% of the recorded topic links in each of four collections: the Georgenberg notes, the Georgenberg verse, Silvatico 1478 and Simon of Genoa 1474 | 90% is “a working choice”. At 75% the list is 50 long, at 95% it is 89 (Herbal_capacity, p. 1) |
| 82 | Five families of preparation added: combine, cook, divide, dry, soak | “The evidence leaves the grouping open” (Herbal_roles, p. 3) |
| 92 | Ten plant materials added: leaf, root, seed, juice and so on | No reliable gain over the 82 in any of five comparisons (Herbal_92_test, p. 3) |
| 104 | Twelve ways of giving a remedy added: drink, smear, apply and so on | The case for these twelve “is weak” (Georgenberg_retention, p. 2) |

This settles a question Claude put to Ed twice. The topics came from Georgenberg. The number 77 depends on all four collections. Pseudo-Apuleius and the Georgenberg dictionary were used to test the list of topics, not to set its length.

**A minimum was computed for the 77 only.** Ed later called 104 “just the minimum we came up with previous” (B 1466). That fits the 77. The other 27 were added by judgement, and no report shows that 104 is a minimum.

**The reports did not find the 104 to be special.** Against other lists of 104 with the same mix of roles, the gain was 0.47 points on the dictionary (null SD 0.26) and 0.07 on the Dicta (null SD 0.20). A looser test gave no clear win either (Georgenberg_retention, p. 1). Herbal_selection reached the same view. The work went ahead with the 104 regardless.

### The tagged herbals

The content used in the early builds was five Latin texts tagged with the 104: the Georgenberg dictionary (26 entries), the Dicta (22), the Georgenberg verse (57), Silvatico (42) and Simon (41). That makes 188 entries, 56,118 words and 8,327 tags (A 3614, B 526). The tagging was automatic. On 24 December 127 tags were found to be wrong words, 108 of them *capitulum*, “chapter”, counted as “head” (B 80). Builds T51 to T75 carried the error (B 1036), and the earlier notations drew on the same file.

The Georgenberg text itself is a machine transcription finished by Claude on 18 December. It has not been collated against every page image.

### What “the seed” was

The word covers three different things in this record.

- **The seed vocabulary** is the 104 described above.
- **The seed notation** is Notation Zero, of 22 December. Its key was dealt by rank: the commonest concept got the commonest Voynich ending, the next got the next, and so on down (A 3623). No key was ever read out of the manuscript.
- **The random seeds** only make a run repeatable. Notations Zero to Seven used 20261222 and 1 to 4, with 77 kept for tuning. The frozen scorecard rests on 20 books, seeds 4000 to 4019.

## 21 to 23 December: from a code to a notation

**The first day went on the wrong model, and that was Claude’s misreading.** Ed asked Claude to find “the 104” and then to “think like a cryptanalyst, not a statistician”. Claude turned the 104 into the key of a word-for-word cipher, first in Latin and then in German.

| Attempt, 21 December | Outcome |
| --- | --- |
| K1, Latin word key (A 193) | Far too loose to read anything |
| C1, looking for the “hot in the first degree” formula (A 215) | Not confirmed; every figure fell below chance |
| K3, a tighter key (A 305) | Failed on Stars and Pharmaceutical |
| Hill-climbing search for a key (A 356) | Passed, then withdrawn: scrambled Latin passed as well (A 408) |
| German, tested by article agreement (A 431) | Falsified after twelve versions of the instrument |

Ed then said: “But that was never my encoding. It was based on the Georgenberg approach of 104 words representing specific glyphs and those combinations becoming vords” (first chat, turn 31). The log carries the correction at A 1003.

Ed’s own form of the idea was then tested in the only way available, by asking whether vords behave like bundles of concepts. Both tests failed on known answers before they reached the manuscript (A 1002 to 1157). So the bundle idea was left untested. It was not refuted, and the log lists it that night as open and unsupported (A 1923).

### Two layers

That night Ed set the premise the rest of the work rests on: “it’s 2 layers.. no one creates a 200 page manuscript of nonsense” (A 1726). The tests that followed ruled out connected prose written vord by vord. They left open a short code whose commonest signs stand for the commonest things. The same table also says that having no hidden layer at all “fits every result” (A 1924). That line has never been overturned.

On 22 December Ed wrote: “I do not believe it’s generated... most likely a constructed language.. you just haven’t figured out the right pieces” (A 2435).

### The design brief, 22 December, 14:18

This is where the build begins. Ed asked what a notation made from scratch would need, and told Claude to think “as a designer not a statistician”. Claude’s answer gave each vord four parts (A 3598):

| Part of the vord | Job in the brief | What became of it |
| --- | --- | --- |
| Start | A link to what came before, with little or no content | Kept. It became the front |
| Tall sign | A drawer: which list we are in | Used up to Notation Four. By Notation Six it said nothing |
| Bench | A yes-or-no mark | The same |
| Ending | The value | Kept. It carries the word |

The brief already moves away from Ed’s proposal. He had described several concept glyphs combining into one vord. The brief offered three designs. Ed chose the job, “the best version of properties of a plant”. The second design on that list was “thinned text”: real words among look-alike padding, with a way to skip the padding. It was not built that day. Zedel I looks much like it, but no log entry says the later fillers were taken from it.

### Notations Zero to Seven

Each was scored on a card of figures measured on the manuscript, 12 rows at first and 15 from Notation Six. Zero to Four were judged on Herbal A, Five to Seven on Herbal B.

| Version | What was new | Whose idea | Rows held | Why it was left |
| --- | --- | --- | --- | --- |
| Zero (A 3610) | One concept a vord, six short lists, starts copied from Herbal A | Claude | 7 of 12 | Too few different vords, weak links between vords |
| One (A 3719) | Medium and degree added; the writer looks ahead four entries | Claude | 10 of 12 | First reported as all twelve. Withdrawn when Ed asked “what does the scribe have in front of them.. show me..” (A 76) |
| Two (A 3988) | Each sheet has its own habit for starts; lines laid out as rows of a table | Claude; the table rows were Ed’s | 11 of 12 | The table rows left a trace of word order that the manuscript lacks |
| Three (A 4035) | Two entries run together | Claude | 9 of 12 | Brought rare vords back, lost the line effect |
| Four (A 4121) | Several ways to write one concept | Claude, on Ed’s request for the closest build | 10 of 12 | Link between vords still half size |
| Five (A 4995) | The link to the last vord made a writing rule for the start | Claude | 10 of 12; 11 with the body’s opening freed too | The start alone cannot carry it |
| Six (A 5120) | Say each property once a page | Claude | 10 of 15 | Worse than Five. A second form, V8, held 12 and gave the rule that only the ending speaks |
| Seven (A 5214) | The writer picks which property to say next to suit the last glyph | Claude | 15 of 15, 14 on unseen halves | Three rows were fitted. It drew on “thousands of counts” (A 5541) |

**The rule that the ending alone says the thing comes from Notation Six, variant V8.** It was adopted because it removed an unwanted echo between vords, not because the manuscript was shown to work that way.

### Ed’s question, and the desk version

On 23 December at 14:47 Ed asked: “But is it still scribal or are you fitting?” (A 5355). At 16:01 he set the aim, “a proof of capability not an exact decoding”, and the yardstick, whether it was any worse than Naibbe.

Seven was then cut down to three small tables and a die. This **desk version** held 10 of 15 rows, against 9 for Naibbe, and wrote only two thirds of the different vords it needed (A 5558). Ed’s own test, a classifier that tries to tell a build from the manuscript, picked it out at once, scoring .961 where .5 means it cannot tell (A 5634). Claude had scored five notations without running that test, although Ed’s record named it as the one that mattered (A 10).

## 23 December, evening: two tables and two dice

**The working mechanism of Zedel I first appears here, in T57, and it was Claude’s design.** Ed had moved the work to a fresh chat and set the goal at 22:17: a workable proof of concept with “more statistical capability than Naibbe with the same or easier level of scribal sophistication”. Asked how, Claude first went back to Ed, who answered that he thought they wanted “a closed list of properties”.

The desk version was scored again on six rows and held two, against three for Naibbe (B 323). Letting a vord hold two properties did not mend it (B 352). At 22:37 Ed wrote: “Come on.. you must have some ideas”.

### T57 (B 377)

A vord is a **front** plus an **ending**.

- **Table one** gives each property one ending. The commonest property gets the commonest ending.
- **Table two** gives the fronts, with a row for each place: start of a paragraph, start of a line, or what the last vord ended in.
- The scribe throws two dice and reads off the front. The front says nothing.
- **To read it back,** strike out everything up to the last tall sign or bench, then go on to the next a, o, e or y. What is left is the ending. This rule is still in Zedel I almost word for word.

The reason logged for using two dice told apart was a fault in the desk version: one die reading five cells can never write a rare front, so rare vords could not arise (B 380). Six ways of using the dice were tried.

T57 held five rows of six on Herbal B and five on Herbal A, against three and two for Naibbe. By the rule written beforehand the verdict was only **partial**, because it needs more look-ups a vord than Naibbe. Two controls limit what it shows:

- Shuffling the properties over the whole text left the same rows held (B 439). The card cannot see content.
- Using one row of fronts for every place lost the effect entirely. The fronts table does the work, and it is counted from the manuscript.

### What was tried on it over the next day

| Change | Result | Fate |
| --- | --- | --- |
| Fronts depend on the kind of ending that follows (T58, B 462) | By its own rule, “does not help”: it gained in two sections of four. But on Herbal B the classifier fell from .986 to .743, with 252 entries in place of 350 | Kept. It became the four blocks of the fronts table |
| Add small words such as *and*, *is*, *in* (T59, B 524) | Easier to tell from the manuscript | Dropped |
| A column of its own for endings in y (T60, B 569) | Helped one section, not the others | Dropped here; a y block came back at T115 |
| Reuse a front from higher up the page (T65, B 784) | Too weak, and the scribe must hunt for it | Dropped |
| Build the front from an opener and a mark (T66, B 823) | Failed | Dropped |
| A usual front for each item, by what the last vord ended in (T72 to T74, B 946 to 1025) | Passed its test | Kept until the T112 search dropped it as costing nothing to lose |
| A double means repeat the last front (T57 on) | Helped neighbouring vords look alike | Kept, in changed form |

### The golden rule, 24 December, 10:10

Ed: “The golden rule that you must observe on all tests is that a scribe would be capable of doing it with relative ease”. The wording of the gate built on it was Claude’s (B 3 to 12). It included a ceiling of 414 table entries, the size of Naibbe’s tables. Ed had set no such limit and said so on 25 December, after the freeze: “I just said it had to be easy”. By then the ceiling had already shaped the search.

### The first lead over Naibbe did not last

Ed had Claude read Greshko’s paper in full (B 863). It showed that the place where Claude cuts a vord in two is Greshko’s own cut, and the log says he should be credited. On Greshko’s 42 measures the build seemed to be ahead. Once Naibbe was given the same section-by-section fitting, the lead was gone (T70, B 897).

## 24 December: from the 104 to a German word list for each section

**The 104 left the build on the afternoon of 24 December.** It took about four hours and several wrong turns.

1. **Language.** Ed asked how the build dealt with language: “It is language agnostic presumably”. Claude had said so at 12:03, and the test did not bear it out (B 81, B 1032). The gap between German and Latin turned out to be mostly one of lists. Once each book had its own list, the *Gart der Gesundheit* came level with the Latin herbals (T79, B 1108).
2. **One fixed vord.** Claude proposed giving the commonest item one fixed vord, *daiin*, a device taken from Greshko (T84, B 1247). Ed: “Shall we use it?” It fitted Herbal A and overshot elsewhere. Asked what *daiin* should mean, Ed called for a tiebreaker from Ortolf, and the answer was “take” (T86, B 1295).
3. **German.** Ed, 13:48: “I think it’s German so I’m betting the house on that” (B 1321). This is a working assumption. No test in the record supports German over another language.
4. **Proper counts.** Ed, 14:44: “before I waste my time, run proper frequency counts”. Counting the full *Gart* of 1487 (138,412 words) showed that Claude’s list was wrong. It had merged different words. “Take” was really two verbs, *nutzen* and *nehmen*, and the commonest content word was *gut* (B 1433 to 1451).
5. **The lead goes again.** Rebuilt on the proper 104, the build lost its clear lead over Naibbe on Herbal A: “an artefact of my word list” (T94, B 1477). Shorter lists came nearer to the manuscript than longer ones.
6. **104 dropped.** Ed, 14:52: “It doesn’t have to be 104 btw.. that was just the minimum we came up with previous. It might be more or fewer” (B 1466). From here the length was open: 78 lines, and later 60.

### Grouping by meaning did not earn its place

T95 asked whether a list grouped by meaning, one line for each property, did better than arbitrary groups. It did not. The build scored 2.22; random groups of the same sizes scored 2.20 and 2.30, and single words 2.26 (B 1543). **So the idea the strand began with, a closed list of properties, made no measurable difference on Greshko’s 42 measures.** Single German words replaced it from T103 on.

### A table for each section

Ed, 17:15: “I think there’s a table per section, unless you can generate the variety we find some other way” (B 1617). And at 18:05: “it’s stars and baths and Trotula etc.. so it needs the vocabulary to go with it” (B 1691).

The evidence for this is mixed, and the log says so.

- One table for the whole book failed. One pair for each Currier language came close. A table for each section fitted a little better but missed the mark set beforehand, two sections of five where three were needed (T100, B 1623).
- A later and stricter test found one strip was not enough for three sections (T108, B 1810).
- **The subject of the word list made no difference.** The right list for a section did no better than the wrong one: 0.246 against 0.240, null SD 0.010 (B 1820).

Separate tables therefore rest on the endings and fronts differing between sections. The idea that the *subjects* differ is Ed’s hypothesis. It is built in, not shown.

T103 also dropped two rules at once: words in the order of the sentence, and a rule by which tall signs changed the meaning of the next ending. Notes on a page could now go down in any order.

### The nine sections and their books

Until 25 December Claude had lumped Astronomy, Zodiac and most of the Rosettes together as “sky”, and had left some folios out. Ed caught it at 06:15 (B 36, B 2184). The nine sections are his list. The books were chosen by Claude from period German texts, helped by Ed’s earlier work on quire 13.

| Section | Words drawn from (B 2193) |
| --- | --- |
| Herbal A, Herbal B | *Gart der Gesundheit*, Ulm 1487 |
| Pharmaceutical | Breslau recipe book, Ortolf |
| Stars; Text and Marginalia | Health book 1443, Mainau book of nature c. 1400, *Practica* 1496 |
| Astronomy | Mainau c. 1400, *Practica* 1496 |
| Zodiac | Health book 1443 |
| Rosettes | Mainau c. 1400, Book of Nature c. 1350 |
| Baths | Three lists on one strip: German bath words; women’s medicine from a Middle Dutch *Trotula*, Bruges ms. 593; texts on water |

For Text and Marginalia and for the Rosettes the choice of subject is a guess (B 2193, B 2213).

## 24 December, evening: the big search and the fillers

**Most of what makes Zedel I look like the manuscript was found by search in under three hours, and two of its foundations had just failed as accounts of the manuscript.**

### Three tests just before the search

| Time | Test | Verdict |
| --- | --- | --- |
| 20:46 | Do the endings behave like content words? (T109, B 1848) | No, in five sections of five. The log noted that T42 had already found this the day before |
| 20:53 | Are vords shortened German words? (T110, B 1882) | No, in any section |
| 20:57 | Are the commonest endings padding, spread evenly? (T111, B 1915) | Falsified, in five sections of five |

At 21:02 Ed wrote: “Ok, go back to running scenarios till you find the best option /goal”. The search was registered at 21:04, with “a few reserved endings” used as fillers as the first option on its list (B 1936).

**The log gives no reason for bringing fillers back seven minutes after the padding test.** T111 had carried a caveat: a scribe whose favourite filler changes from sheet to sheet would look like content. The search did include favourites for each folio. The two fit together, but neither entry says that one led to the other, so no such link is claimed here.

Fillers had one earlier outing. T95 wrote a single filler vord after a throw totalling seven, and that was the largest gain of any rule tried that afternoon (B 1510).

### How the search ran (T112, B 1936 to 2015)

About 4,800 builds were scored in rounds. Claude chose the options, the yardsticks and the stopping rule. The target was a new card of 24 measures. Vord length, and later a second yardstick, were added when the first one missed something. Changing the target after seeing results is recorded as such (B 1962).

The steps that shaped the result:

1. **Whole filler vords read off a table were worse.** Reserved filler *endings* with a thrown front were better (B 1948). So a filler is made in the same way as a word.
2. **Rare vords turned out to be two pieces run together.** About half the rare endings in the manuscript were a common ending plus a short vord. Hence closing up short fillers (B 1948).
3. **The scribe was throwing too often.** The first engines used chances that one throw of two dice cannot give. Claude logged this as a breach of its own gate after six rounds. The engine was rewritten so that every chance came off real dice, and the search went on from there (B 1955).
4. **A limit of seven glyphs** on closed-up vords, because some had grown absurdly long.
5. **A double repeats the last front** came back from the older design, because it cured a fault in the rhythm of lengths.

The first winner failed its test on sections held back: ahead in one of three (B 1977). The search was run again on five sections, and the figures below come from that second run (B 1996).

| Rule | What the score lost without it |
| --- | --- |
| Six bare vords | 0.29 |
| Closing up short fillers | 0.27 |
| Last front again on a double | 0.25 |
| Three favourite fillers for the page | 0.18 |
| Copying the filler above | 0.12 |
| A filler at the end of each line | 0.10 |
| The page’s own front | 0.07 |

Dropped at no cost: a list of openers, special line-end endings, usual fronts.

### One throw becomes two

The second winner was frozen at 22:43 and tested on unseen pages. It was ahead of the refitted Naibbe on all three yardsticks, but by a clear margin on only one: 1.40 (0.23) against 1.90 (0.06). Six minutes after freezing it, Claude’s own check found a fault. Reading each throw twice tied the front of one vord to the ending of the next, a link the manuscript hardly has (B 2006). Two throws a vord cured it. That version was therefore made after the unseen pages had been looked at.

**What this cost.** About three vords in ten now carry a word. The log says plainly that the share of fillers, and which endings are fillers, “were chosen to fit; nothing here shows the manuscript HAS fillers” (B 2014).

A last round of tuning at midnight split the fronts table into four blocks by the first sign of the ending (a, e, o, y) and made closing up happen two times in three. This took the sheet from 340 entries to 412 (T115, B 2085).

## 25 December: the line rules and the freeze

**The last layer came from Ed’s Super Grammar, which Claude had not read.** Claude’s search had thrown out two real features of the manuscript because its own yardstick did not reward them.

At 00:02 Claude had reported that the rule about which sign may follow which across a space “does not help” (T115, B 2081). At 06:30 Ed said he was “more worried about how you’ve been doing your stats”, and a minute later: “surely LAAfU is the easiest of all to match.. Did you even look at our super grammar? Every rule is there”. At 06:44 he told Claude to read every rule in it.

Three things followed within the hour.

- **An audit of the statistics (T120, B 2218).** Entropy and the Zipf slope came out well for any table counted on the manuscript. Real vords drawn at random were nearer than the build on both. So two of the three figures Claude had called close were no credit to the rules (B 28). From here, real vords dealt out by place served as the baseline.
- **Two faults found.** Every sheet used endings in m inside the line, where the manuscript keeps m for the line’s end (B 2258). And the rule on what may follow what, CONNECT, had been wrongly rejected. Claude’s combined yardstick was retired as a judge of rules (B 26, B 2294).
- **Ed’s rules built in (T121 to T124).** m at the end of a line, openings chosen by the vord above, and the rule on neighbours.

The neighbour rule was first a card of seven lines. That broke the gate on ease, so it was cut to two lines, which scored as well: 19 checks held against 18 (B 2313 to 2326). Four rounds were run after seeing results, and the log lists what was dropped on the way: rewriting a vord from two to five back, and setting q before *ok* or *ot* after every y. Rules for the rhythm of lengths were tried next and rejected (T127, T128).

Ed, 08:43: “Can we now baseline?” The build was frozen at 08:45 (T129, B 2459). It was named Zedel on 27 December, so the name played no part in the design. Ed chose it for Liechtenauer’s fencing *zedel*, a short mnemonic verse that is obscure without its gloss.

### The mechanism as frozen

1. One sheet for each section holds a strip of up to 60 German words with their endings, ten filler endings, a filler table, a fronts table and six bare vords. The largest sheet has 412 entries. All nine together have 3,550.
2. At the top of a page the scribe throws for the page’s own fillers and fronts.
3. For each vord, the first throw says what comes next: a word one time in three, otherwise a filler. That gives the ending.
4. The second throw gives the front, read by the place in the line and the kind of ending.
5. A few short rules follow from what stands above and just before. Short fillers may be closed up to a neighbour.
6. To read it, find the last bench or tall sign and take the ending after it. If that ending is on the strip, it is that word.

### Where each part first appears

| Part of Zedel I | First seen | Brought in by |
| --- | --- | --- |
| A closed list written in signs | Before 21 December | Ed, with ChatGPT |
| A layer that says something under a layer that does not | 21 December, night | Ed’s premise |
| One concept a vord; commonest gets the plainest ending | Notation Zero, 22 December | Claude |
| Only the ending speaks | Notation Six, 23 December | Claude |
| Two tables, two dice, the reading rule | T57, 23 December | Claude; the cut is Greshko’s |
| Fronts chosen by the kind of ending | T58, 23 December; four blocks at T115 | Claude |
| German words | T87, 24 December | Ed’s bet |
| A sheet for each section, its own vocabulary | T100 to T119 | Ed |
| Fillers, page favourites, closing up | T112, 24 December | Claude, by search |
| Line-end m, houses, openers, neighbours | T121 to T124, 25 December | Ed’s grammar; Claude’s dice wording |

### How it scored at the freeze

| Measure | Zedel I | Best Naibbe | Real vords dealt by place |
| --- | --- | --- | --- |
| Super Grammar checks held, of 25 | 19 | 6 | 12 |
| Distance on Greshko’s 42 measures, lower is nearer | 1.69 (SD 0.17) | 3.03 (0.14) | 1.47 (0.14) |
| Words read back wrong | 0 of 240,102 | not applicable | not applicable |

Against Naibbe the gap on the 42 measures is 1.33, combined SD 0.22, a ratio of 6. Two later corrections narrow this. It leads clearly in five sections of nine, where six were needed (B 24). And most of the lead comes from the order of the vords, not from the vords themselves (B 23). The baseline of real vords is nearer to the manuscript than Zedel I is.

## What was abandoned, and the reason recorded at the time

The reasons fall into four kinds. They carry different weight, so they are kept apart here.

| Abandoned | Reason logged | Kind of reason |
| --- | --- | --- |
| 104 as a word-for-word key, Latin and German | Failed its tests, and was never Ed’s model (A 1003) | Test, and Ed |
| Several concepts bundled in one vord | Never properly tested. Replaced by one concept a vord when Notation Zero was designed (A 3618) | Claude’s choice |
| Tall sign as drawer, bench as mark | The ending alone removed an unwanted echo (A 5176) | Score |
| Choosing what to say next so that it fits the last glyph | Too much to weigh at a desk; cut to four waiting items, then gone in T57 | Ease |
| Lines laid out as rows of a table | Left a trace of word order the manuscript lacks (A 3999) | Test |
| Small joining words on the list | Easier to tell from the manuscript (B 524) | Score |
| Reusing a front or a whole vord from earlier on the page | The scribe must hunt for it (B 86) | Ease |
| A longer list of 150 | More different vords, but the common ones thinned out (B 1138 to 1183) | Score |
| Merged concepts, and the 104 itself | Proper word counts showed the merging was wrong (B 1433, B 1477); Ed opened the length | Test, and Ed |
| Grouping by meaning | Random groups did as well (B 1543) | Test |
| Tall sign shifts the meaning of the next ending | Notes in any order did as well with one rule fewer (B 1699) | Score, and ease |
| One table for the whole book | Failed (B 1623, B 1810) | Test |
| One throw a vord | Tied each front to the next ending (B 2006) | Test |
| Four line rules from quimqu’s Quimpu | Did not improve the yardstick (B 2043) | Score |
| Seven-line neighbour card | Broke the gate on ease; two lines did as well (B 2313) | Ease |
| Rules for the rhythm of lengths | None gave both effects needed (B 2398 to 2458) | Test |

Where the reason is “score”, the part was dropped because Claude’s yardstick of the moment fell. That is a weak reason. **It was wrong at least twice:** the neighbour rule and the line-end m were both thrown out by score and had to be put back.

## Who proposed what

**Ed set the direction and most of the constraints. Claude designed the mechanism and nearly all the tests. Several of the corrections that mattered most came from Ed asking a short question.**

| Ed’s proposals | In his words, or where |
| --- | --- |
| Georgenberg as the model: 104 concepts written in glyphs | First chat, turn 31 |
| Two layers; not nonsense | A 1726 |
| A constructed language, built from the right pieces | A 2435 |
| Design it as a designer would; the job is the properties of a plant | A 3598, A 3610 |
| Lines as rows of a table | A 3988 |
| A proof of capability; Naibbe as the yardstick; the classifier as the judge | A 5506, A 5615 |
| The golden rule | B 3 |
| German | B 1321 |
| The length need not be 104 | B 1466 |
| A table and a vocabulary for each section; the nine sections | B 1617, B 1691, B 2184 |
| Build from the Super Grammar | B 2245 |
| Audit the statistics; stop and freeze; the name | B 2218, B 2459, B 2971 |

| Claude’s contributions | Where |
| --- | --- |
| Reading the 104 as a cipher key, wrongly | A 193 to 1000 |
| The four-part vord, one concept a vord, all assignments of endings | A 3598, A 3618 |
| “The ending alone says it” | A 5176 |
| Two tables, two dice, the reading rule, doubles | B 377 |
| The gate that put the golden rule into numbers, including the 414 ceiling | B 3 to 12 |
| Fillers, closing up, page favourites, two throws; the search and its yardsticks | B 1936 to 2015 |
| The wording that turned the grammar’s rules into dice | B 2260, B 2302 |
| The registrations, controls, retractions and scoring | Throughout |

| Others | What came from them |
| --- | --- |
| ChatGPT | The 112 categories, the cuts to 77 and up to 104, the tagging, and the December reports. Whether Ed or ChatGPT proposed each step is not recoverable from here |
| Michael Greshko | The cut between the two halves of a vord, the fixed vord, the benchmark and the refitting method |
| Daniel Gaskell and Claire Bowern | The script that computes the 42 measures (B 2372) |
| quimqu | The Quimpu writer, used as a comparison. Its line rules were tried and dropped |

### Ed’s questions that changed the build

- “What does the scribe have in front of them.. show me..” exposed a fault in Notation One and withdrew its result (A 76).
- “Is it still scribal or are you fitting?” led to the desk version (A 5355, A 5558).
- “Run proper frequency counts” exposed the merged words (B 1433).
- Asking what “sky” was as a section gave the nine sections (B 2184).
- “Did you even look at our super grammar?” restored the neighbour rule and the line-end m (B 2245).

## Where the record does not support a tidy story

It would be easy to write that a herbal vocabulary was refined step by step into a notation. The logs do not show that.

1. **The 104 did not lead to the mechanism.** The two tables and two dice of T57 work the same with any list. When the 104 was removed, the machinery did not change.
2. **Ed’s original idea has not been built or properly tested.** It was that several concept glyphs combine to make one vord. Notation Zero replaced it with one concept a vord, a choice Claude logged as its own (A 3618). Putting two entries in one vord was tried in Notations Three and Four and on the desk version (A 4035, A 4132, B 352), and given up. Zedel I is a different scheme from the one Ed proposed.
3. **One ending for one word was kept against our own results.** T42 and T109 both found that the manuscript’s endings do not behave like content words. Zedel I gives each content word an ending all the same. It can be defended as a proof of capability, which was Ed’s stated aim. It cannot be read as an account of the manuscript.
4. **Fillers were adopted minutes after padding was falsified,** and the log gives no reason.
5. **The subject matter does no visible work.** Wrong word lists fitted as well as right ones (B 1820), and random groups as well as groups by meaning (B 1543).
6. **Much of the likeness is copied.** The fronts and filler tables are counted from the manuscript. So the build shares the manuscript’s habits partly because it was given them.
7. **A ceiling nobody asked for shaped the search.** The limit of 414 entries was Claude’s reading of the golden rule. It was applied from 24 December until after the freeze.
8. **The goal was only half met.** Zedel I is ahead of Naibbe on structure. The claim that it needs no more apparatus was withdrawn on 25 December (B 22). It uses 3,550 entries over nine sheets against 414, more look-ups a vord (1.67 against 1.53), and carries less: 1.8 bits a vord against 6.1. Nobody has timed either by hand.
9. **The yardsticks moved.** Six rows, 15 rows, 42 measures, 24 measures, a combined score and 25 checks were each the main judge at some point. Changes were logged when made, and some came after results were seen.
10. **Having no hidden layer still fits.** The line logged on 21 December, that a generator alone “fits every result”, has not been overturned by anything here.

### Later work that bears on this

After the freeze, a notation built by joining kinds and places was tried as a second generation (T144 to T147). It is not part of Zedel I and is left out of this account.

## What this account is uncertain about

- **The step from 112 to 104.** The reports show what was done, not who asked for it. Ed’s conversations with ChatGPT would settle it.
- **Claude writing its own history.** The logs are Claude’s and so is this account. Ideas may be credited to Claude that began in something Ed said and the log did not quote. Ed should check the attribution tables first.
- **Ed’s approvals.** Many steps were put to Ed as a proposal and answered “Yes”. They are credited to Claude here. Whether a yes makes a decision shared is a matter of judgement.
- **Parts read by heading only.** The ink and spacing tests of 22 and 23 December are not covered. The log’s own summary says they tested elements of the notation, but a design decision could be hidden there.
- **Random seeds.** The log was not audited for runs repeated on a new seed after a poor result.
- **Figures.** They are quoted from the logs and the frozen scorecard. None was recomputed for this account.

**Odds that these statements stand for 60 days** (judgement, not measurement): the 77 as the smallest list at 90% coverage in four collections, 95%. The front and ending design as Claude’s, on 22 and 23 December, 90%. No recorded reason for the return of fillers, 85%. The attribution tables with no more than two changes after Ed’s check, 60%.

## Sources

**Logs and frozen files,** on GitHub, repository Voynichdecomp, branch research/two-layer-20261225:

- [Log A, T1 to T50](https://github.com/digitalgoldfisj79/Voynichdecomp/blob/research/two-layer-20261225/research/two_layer_20261225/earlier_T1_T50/4_RESULTS_running.md)
- [Log B, T51 to T148](https://github.com/digitalgoldfisj79/Voynichdecomp/blob/research/two-layer-20261225/research/two_layer_20261225/RESULTS_fresh_20261223.md)
- [The frozen build, its rules and scorecard](https://github.com/digitalgoldfisj79/Voynichdecomp/tree/research/two-layer-20261225/research/two_layer_20261225/baseline_v1)

A few of Ed’s rough remarks are paraphrased in the GitHub copies. Line numbers are the same.

**ChatGPT’s reports of 20 December,** in Ed’s Drive:

- Georgenberg_Vocabulary and the longer version
- Herbal_capacity, the 77
- Herbal_roles, the 82
- Herbal_92_test, the 92
- Herbal_bundles and Georgenberg_retention, the 104
- Herbal_selection

**Chats:** Voynich cipher key analysis, 21 to 23 December, and Georgenberg files in Drive, finished 18 December. The second chat of this work is the one that produced this account.

**Published work used in the build:** Michael Greshko’s Naibbe paper, *Cryptologia* 2025, doi 10.1080/01611194.2025.2566408. Daniel Gaskell and Claire Bowern’s 2022 measures of meaningless text.
