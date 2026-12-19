# From a recording to a draft score

When two violins cross, it's easy to hear both notes and still give each player the wrong one. I built this project to get a first draft into MuseScore and to make those mistakes easier to hear.

For a duet, the program transcribes the mix and divides the notes between the two parts. For a song, it separates the lead voice, backing vocals and instruments before transcribing them. The output includes MIDI to listen to and MusicXML to edit.

## Try a recording

Use Python 3.10. The separation models download on the first run and take several gigabytes. I used a GPU with about 8 GB of memory.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

### Two violins

```bash
python -I scripts/duet.py path/to/duet.wav out/my_duet
```

Open `out/my_duet/score.musicxml` to play through the parts. For editing, start with `duet.musicxml`, which marks uncertain notes in color. Listen to `check_parts.wav` on headphones to hear one violin in each ear. If a line jumps between players, compare `check_duet.wav` with the score. It plays the original on the left and the transcription on the right.

If you know the second violin plays alone for the first 13 seconds, add `--solo 0-13:2`. Try `--roles` for a passage where one player holds long notes while the other moves.

### A song with vocals

```bash
scripts/run_pop.sh path/to/song.wav my_song
```

Look in `out/my_song/` for the stems, a tempo-aligned MIDI file, a score for lead voice, backing vocals and bass, a chord chart and a report. Use a recording you have permission to transcribe.

### Violin and piano, solo piano or string ensemble

The [YourMT3+ wrapper](scripts/run_yourmt3.py) needs the model's inference code and checkpoint in `tools/yourmt3/` and its own environment in `.venv_mt3`. Those files are separate from the base installation.

```bash
.venv_mt3/bin/python scripts/run_yourmt3.py path/to/sonata.wav out/my_sonata/model.mid
python -I scripts/ensemble.py path/to/sonata.wav out/my_sonata/model.mid out/my_sonata --strings 1
scripts/render_score.sh out/my_sonata/score.musicxml
```

This example uses one violin. The last step needs MuseScore and produces a PDF. For a performance with a lot of rubato, open [tap_along.html](scripts/tap_along.html) locally and tap the beat as you listen. Save the result as `taps.json` and add `--beats taps.json` to the ensemble command.

## How often does it get the notes right?

I compared the duet transcription with 4,318 annotated notes from nine two-violin recordings in [URMP](https://labsites.rochester.edu/air/projects/URMP.html).

| Measure | Rate |
|---|---|
| Real notes found | 89.9% |
| Written notes that are real | 88.1% |
| Found notes placed in the right player's part | 84.2% |
| Fast notes (under 0.15 s) found | 81.6% |
| Upper note found when the violins play in octaves | 73.4% |
| Notes 10 dB or more quieter than the other violin found | 84.5% |

A missed note and a note on the wrong staff are different problems. The detector found nearly nine notes in ten. Of the notes it found, about one in six went to the wrong player. Quiet passages, fast runs and octave doublings are worth checking by ear.

Some settings came from these same pieces. YourMT3+ also trained on URMP. The separate tests below use published scores and other recordings to see how well the methods transfer.

## Listening tests and experiments

<details>
<summary>How the detector distinguishes a sustained note from a repeated note</summary>

The detector tends to write one held note as two or three, and on these pieces a back-to-back pair of the same pitch is a real repeated note about as often as it is a continuation, so merging them blindly costs 17 points of notes found. The recording settles it instead: at a real attack the level of that pitch jumps by a median of 6.8 dB and dips by 6.3 dB first, against 1.9 and -0.1 for a continuation, and a note is joined to the one before it only when neither shows. That check took the share of written notes that are real from 74.7% to 88.1% for 2.4 points of notes found; its two thresholds were chosen on half of the pieces, so part of that gain is in-sample (the held-out halves gave 13 and 15 points). What remains among the extra notes is mostly overtones an octave or a twelfth above a real note.

</details>

<details>
<summary>Separating piano and strings with YourMT3+</summary>

The built-in detector writes notes without saying what played them, which is why a piano swamps the violin parts. [YourMT3+](https://github.com/mimbres/YourMT3) (Chang et al., 2024; Apache-2.0, open weights) is a transcription model trained across many instrumentations that writes one track per instrument, and `scripts/run_yourmt3.py` runs it so that `scripts/duet.py --notes-from` can take its strings track as the notes to divide between the two players, carrying everything else along as an accompaniment part.

| | Built-in detector | YourMT3+ |
|---|---|---|
| Two violins and piano, checked against the score: share of violin-part notes that are violin notes | 18% | **61%** |
| Same piece: violin notes found, above the chance level | 43 points | 47 points |
| Same piece: violin notes placed in the right part, after the split by side | 83% | **86.5%** |
| Two-violin benchmark: written notes that are real | 87.5% | **96.8%** |
| Two-violin benchmark: upper note found when the violins play in octaves | 73.9% | 86.3% |

The benchmark row flatters the model, since URMP is among the data it was trained on; the piece with piano is one it had never seen, and is the fairer evidence. It still missed about four violin notes in ten there, it puts both violins on a single strings track (so the split remains this project's job), and on a reverberant two-violin recording with no answer key about half of its notes were the same pitch written again, most of them without a fresh attack in the audio, with 152 notes credited to a piano and a saxophone that were not there. `--join-held` applies the held-note check to its notes; it is off by default because it cost about two points of notes found on both recordings that have an answer key. `--lowest G3` moves anything below the instruments' range out of their parts.

```bash
.venv_mt3/bin/python scripts/run_yourmt3.py recording.wav out/my_piece/model.mid
python -I scripts/duet.py recording.wav out/my_piece --notes-from out/my_piece/model.mid --lowest G3
python -I scripts/duet.py recording.wav out/my_piece --notes-from out/my_piece/model.mid --lowest G3 --cross-check   # mark notes only one detector wrote
```

The model listens in windows of about two seconds, and a note that crosses the edge of a window is often cut in two, started late or lost. `run_yourmt3.py` therefore transcribes each recording twice, the second time with the window edges moved by half a window, and joins the two: a note both passes wrote is taken from the pass whose window edge is farther from it, and a note only one pass wrote is kept when it lies farther from that pass's edges than from the other's. Nothing in that rule was tuned. On the six recordings with a score it raised recall and precision together on every one, F from 74.4 to 75.7 on average and most on the Mozart quartet (82.0 to 84.2) and the Telemann (75.9 to 79.1), for twice the running time (`--single` runs one pass). A learned rule that kept or dropped each note from both note sources by its loudness, length, overtone relations and the like was also tried, trained on five recordings and tested on the sixth: it moved F from 72.2 to 72.6 on average, up on one recording and down on another, and was not adopted.

The model's code and checkpoint are not part of this repository: they go under `tools/yourmt3/`, with their own environment in `.venv_mt3`.

</details>

<details>
<summary>Six recordings compared with published scores</summary>

The benchmark above is studio audio that the instrument-aware model was trained on, so the fairer test is recordings from outside any training set, checked against scores that are already machine-readable (the music21 corpus and the Mutopia Project), with no page reading involved. `scripts/eval_ensemble.py` lines the score up with the recording, finds the transposition if the edition or the tuning differs, and counts.

| Recording | Notes found (recall): model | plain detector | Written notes in the score (precision): model | plain detector | Found notes given to the right player |
|---|---|---|---|---|---|
| Bach, Prelude in C, BWV 846 (piano) | **98%** | 88% | **95%** | 60% | one player |
| Mozart, quartet K. 458, Adagio | **90%** | 75% | 78% | 76% | 83% of four |
| Joplin, Maple Leaf Rag (piano) | **97%** | 85% | **98%** | 85% | one player |
| Telemann, canonic sonata no. 1, Vivace (two violins) | 81% | **83%** | 76% | **82%** | 80% with the canon rule, 50% without |
| Beethoven, quartet Op. 18 No. 1, Adagio (live) | 50% | 43% | 43% | 44% | 71% of four |
| Bach, chorale from the motet BWV 227 (choir; one pass of the model) | 43% | 53% | 42% | 40% | 78 to 85% of four |

Between 6% and 32% of notes would count as found by coincidence, most on the rag, whose sections repeat. Three things stand out. The instrument-aware model is not uniformly better: on two violins alone the plain detector with the held-note check matches or beats it. A live quartet in a slow movement is far harder than a studio one, and even ignoring fine timing only 68% of its pitches turn up in the right five-second stretch, against 89% for the Mozart. And voices are the weakest case of all: the model hears a choir mostly as strings and finds two notes in five, the plain detector finds the sopranos (81%) and loses the tenors (32%).

Dividing four players uses the same evidence as dividing two, plus the lowest note each instrument can produce (`split_voices` in `scripts/duet.py`); it beats stacking the notes top to bottom on the quartets and loses to it on the chorale, where all four voices move together. A canon defeats both, because the two players share one register and one line; there the players are told apart by the delay between them, found from pairs of notes that come back a fixed time later (`--canon`). Ordinary accompaniment figures repeat just as strongly at short delays, so that rule is an option and not automatic. Left/right position, which settled the two violins with piano, adds about a point on these quartets: the four players sit too close together in the stereo image.

### When the two detectors agree

The plain detector and the instrument-aware model are different networks trained on different recordings, so the working guess was that they seldom invent the same note. `scripts/eval_detectors.py` tests it by pairing their notes one to one (same pitch, starts within 0.15 s) and scoring each group against the score.

| Recording | Precision when both wrote the note | Only the model wrote it | Only the plain detector wrote it | Recall of the agreed notes alone | Recall of everything either wrote |
|---|---|---|---|---|---|
| Mozart quartet | **95%** | 73% | 46% | 64% | 95% |
| Bach prelude (piano) | 95% | 93% | 11% | 85% | 98% |
| Telemann (two violins) | **91%** | 59% | 70% | 71% | 91% |
| Joplin rag (piano) | 99% | 96% | 49% | 82% | 98% |
| Bach chorale (choir) | **72%** | 38% | 38% | 13% | 71% |
| Beethoven quartet (live) | 59% | 37% | 31% | 30% | 58% |

Agreement is the best single sign that a note is real on every one of the six, by 21 to 34 points over either source alone wherever strings or voices are involved, and it asks nothing about the instruments. On a piano the model needs no help: what only the plain detector wrote there is mostly overtones. `duet.py --cross-check` puts this to use. Notes only one source wrote are kept and coloured blue in the score, so the page shows which notes to check by ear. When the model hears one family almost alone (nine notes in ten), the notes only the plain detector wrote are added as well, since nothing else is playing that they could belong to; on the Telemann duet that lifts the notes found from 81% to 87%, with the doubtful 38% marked. With a piano in the room the plain detector's extra notes cannot be told from piano notes (8% of them are violin notes on the piece with piano), so there the rule only marks. Counting a note as agreed when the other source merely has that pitch sounding was tried and dropped: it mostly confirms the extra pieces of a held note that one source wrote in fragments.

The score is laid over the stretch of the recording where something is heard, from the first note to the end of the last, not over the whole file. Pinning the score's first note to the file's first second had shifted every opening that starts with silence (0.8 s on the piece with piano, where the first seconds of piano then looked missing), and correcting it raised the notes found on all eight recordings with a score, most on the rag (84% to 91%) and the prelude (93% to 97%); the right-player figures above were measured before this correction.

Lining the score up by individual notes instead of by harmony cut the typical timing error on the benchmark from 47 ms to 27 ms, and slow movements needed the score stretched to the recording's length first, since the alignment cannot bend the tempo by more than a factor of two.

</details>

<details>
<summary>A further 18 recordings with the settings held fixed</summary>

The rules above were shaped on about a dozen recordings, so what matters is whether the numbers hold on pieces nothing was fitted to. Eighteen more were added, **104 minutes of music and about 56,000 printed notes**, each a commercial recording fetched from YouTube and checked against an edition from the Mutopia Project, with every setting left as it stood. Seven are movements for violin and piano and are in the next section; these are the other eleven.

| Recording | Notes found (recall): model | plain detector | Written notes in the score (precision): model | plain detector | Found notes given to the right player |
|---|---|---|---|---|---|
| Mozart, piano sonata K. 545, first movement | **97%** | 84% | **93%** | 88% | one player |
| Debussy, Clair de lune (piano) | **90%** | 78% | **88%** | 59% | one player |
| Satie, Gymnopédie No. 1 (piano) | 90% | 88% | **89%** | 44% | one player |
| Mozart, quartet K. 421, first movement | **85%** | 62% | 67% | 75% | 72% of four |
| Mozart, quartet K. 465 "Dissonance", first movement | **81%** | 63% | 74% | 77% | 74% of four |
| Beethoven, quartet Op. 18 No. 4, first movement | **84%** | 62% | 81% | 83% | 76% of four |
| Mozart, Eine kleine Nachtmusik, first movement (played by a quartet) | **75%** | 38% | 69% | 75% | 67% of four |
| Telemann, canonic sonata no. 1, whole (two violins, another duo) | 85% | 80% | 82% | 80% | 50% of two |
| Telemann, canonic sonata no. 2, whole (two violins) | 83% | 76% | 69% | 76% | 49% of two |
| Pachelbel, Canon (three violins and continuo) | **82%** | 70% | 66% | 61% | 45% of four |
| Bach, concerto for two violins BWV 1043, whole (six parts) | 68% | 58% | 63% | 66% | 48% of six |

Between 8% and 37% of notes would count as found by coincidence. Over all eighteen the instrument-aware model finds more of the printed notes than the plain detector on every one, 68 to 97% with a median of **87%** against 66%, and a median of 84% of what it writes is in the score against 75%. The earlier finding about agreement holds without exception: a note both sources wrote is in the score 85 to 97% of the time (median **93%**), against a median of 76% for a note only the model wrote and 42% for one only the plain detector wrote, and the agreed notes beat the model's own precision on all eighteen, by 2 to 27 points.

The studio quartets come out a little below the Mozart Adagio of the first six, with 72 to 76% of found notes in the right player's part where guessing would give about 31%. The double concerto is the hardest thing tried so far: fourteen minutes with two soloists, an orchestra and a harpsichord, of which the two solo violins are found 89% and 85% of the time, the orchestral violins 80% and 74%, the continuo 65% and the viola 58%. The model wrote about 3,000 notes for the harpsichord on a piano track, and dividing six parts is beyond a splitter built for two to four: following the lines places 34% of notes, stacking them top to bottom 48%, guessing 23%.

Canons remain the case where the players cannot be told apart. The rule that separates them by the delay between the two parts works on one movement with one delay; a whole sonata has three movements and three delays, the rule was not applied, and the split is no better than guessing on both sonatas (and 45% on the Pachelbel, where three violins share one line and one register). The Pachelbel's low precision is at least partly the continuo, whose chords the player makes up over a bass line that is all the score prints.

Two things about answer keys came out of this batch. A recording of a whole work is checked against the files of its movements joined end to end, and how long each movement lasts relative to the first is fitted to the recording (`scripts/join_scores.py`, which leaves the result in `joined.json` for `scripts/score_metre.py`); that fit was flat until it was done at the recording's pitch, because the Telemann files sound an octave below the playing. And one recording was of the wrong piece: an upload titled as the second canonic sonata was another sonata of the set, which showed as a best pitch match of 84% at a transposition of eleven semitones, where the right recording gave 100% at an octave. A pitch match well short of that, at an interval no edition would be transposed by, now reads as "wrong piece" before any number is believed.

</details>

<details>
<summary>Violin sonatas and the problem of assigning hands</summary>

A violin sonata asks two questions at once: is each note heard, and is it given to the right instrument and, for the piano, the right hand? Seven movements were scored against published scores from the Mutopia Project, whose files keep the violin, the right hand and the left hand as separate parts (`scripts/join_scores.py` builds the answer key, `scripts/eval_parts.py` scores it). The recordings are commercial ones fetched from YouTube: Perlman and Barenboim, Hahn and Zhu, Perlman and Ashkenazy, Laredo and Gould.

| Movement | Violin found | Right hand found | Left hand found | Strings track: notes that are violin notes | Piano track: notes that are piano notes |
|---|---|---|---|---|---|
| Mozart K. 379, Adagio – Allegro | 90% | 84% | 86% | 80% | 72% |
| Mozart K. 379, theme and variations | 78% | 94% | 87% | 82% | 88% |
| Beethoven Op. 30 No. 2, first movement | 90% | 93% | 96% | 87% | 86% |
| Beethoven Op. 47 "Kreutzer", first movement | 84% | 89% | 91% | 75% | 84% |
| Bach BWV 1017, Siciliano (on piano) | 91% | 94% | 95% | 75% | 95% |
| Bach BWV 1017, second movement | 99% | 98% | 98% | 89% | 84% |
| Bach BWV 1017, fourth movement | 98% | 99% | 98% | 96% | 96% |

Between 5% and 24% would count as found by coincidence. The Beethoven sonatas, and probably the Bach, are among the pieces the instrument-aware model was trained on (in other recordings), so the Mozart is the fair test. Notes are almost never given to the wrong instrument: 1 to 3% of violin notes land on the piano track, 6% in the variations where the violin accompanies. By register the violin is found 78% of the time on its lowest string, 88 to 93% in the middle and 75% from C6 up, and up there most of the shortfall is fast passagework a fraction of a second off the key, not notes written in the wrong octave (2.6%).

Seven more movements were scored later with nothing changed: two Beethoven finales, Dvořák's four Romantic Pieces and the Bach–Gounod Ave Maria.

| Movement | Violin found | Right hand found | Left hand found | Strings track: notes that are violin notes | Piano track: notes that are piano notes |
|---|---|---|---|---|---|
| Beethoven Op. 30 No. 2, finale | 91% | 91% | 94% | 86% | 87% |
| Beethoven Op. 47 "Kreutzer", finale | 88% | 92% | 92% | 86% | 86% |
| Dvořák, Romantic Pieces Op. 75, No. 1 | 90% | 79% | 88% | 98% | 93% |
| Dvořák, Romantic Pieces, No. 2 | 92% | 88% | 82% | 75% | 79% |
| Dvořák, Romantic Pieces, No. 3 | 74% | 95% | 86% | 96% | 93% |
| Dvořák, Romantic Pieces, No. 4 | 82% | 92% | 89% | 83% | 88% |
| Bach–Gounod, Ave Maria | 82% | 91% | 86% | 64% | 93% |

These sit in the same range as the first seven: the violin is found 74 to 92% of the time and each hand 79 to 95%, with 2 to 36% counting as found by coincidence (most in the second Dvořák piece, which repeats one figure throughout), and only 1 to 2% of violin notes land on the piano track. The weakest column is the Ave Maria's strings track, where a third of the notes are not the violin's.

Two things about answer keys had to be put right before these numbers meant anything, and both are now part of every comparison with a score. Players take repeats that a score file does not write out, and leave out ones it does: the alignment may now jump within the score (`layout_with_repeats` in `scripts/eval_score.py`), at a price high enough that only a whole section played again, or left out, pays for it. That found the variations' repeats and the theme's return before the coda, the exposition repeat that the Kreutzer recording omits, and a mistake in an earlier answer key: the rag's first strain is played twice and the score file had it once, which had cost it six points of recall and fifteen of precision. And the parts of a score file can be out of step with each other: in the Mozart variations the violin part of the file runs a third to two thirds of a second late against the piano for four of the variations, and the transcription was being marked wrong for being right. Each part is now allowed to slide by up to a second against the others, twenty seconds at a time, when that makes clearly more of its notes coincide with notes heard by the built-in detector (`settle_parts`); it moved the violin in the variations (62% found became 78%) and nothing in the other six movements.

The last two columns pair written notes with score notes one to one, which is strict in a way that is not about wrong notes: a trill the score prints as one note, a tremolo with a stroke more or fewer, or a note half a second off its place all count against the track although every pitch is right. Asked only whether the pitch was sounding in the score at that moment, 86 to 98% of the strings track's notes and 86 to 97% of the piano track's are right, 0 to 5% are the other instrument's note, and 2 to 12% are sounding nowhere in the score; the highest of those is a movement full of trills, whose upper notes the score does not print.

A third check on answer keys came out of Smoke Gets in Your Eyes, whose key, read from pages, had lost an 8va line: a stretch of a single-line part that the recording hears an octave from where the key has it is moved (`settle_octaves`), unless another part of the score has that octave there, since a line doubled in octaves by another part looks the same. It moved fourteen notes of the first violin in that key, raising the measured recall and precision of the violins there from 66.8% and 72.6% to 68.6% and 74.5%, and nothing in the seven sonata movements or the two quartets.

In the written score the piano part is divided between the hands by a split that follows the widest gap between the notes sounding together, lets each hand span about a ninth, and moves only when that pays (`split_hands` in `scripts/duet.py`). Against the right- and left-hand staves it placed 88.9% of piano notes in the right hand against 87.2% for a fixed split at middle C, better on five movements and worse on two.

</details>

<details>
<summary>How closely the beat trackers follow a performance</summary>

Writing a recording as sheet music means finding where every beat falls, however much the tempo moves, and where each bar begins; the notes are then placed between the beats around them. The scores above give the true beat times of six recordings, so both beat finders were checked against them, in the score's own meter. "In step" is the share of the piece where the found beats keep matching the true ones, at the notated beat or at twice or half its rate.

| Recording | Meter | Old beat finder: in step | Beat This!: in step | Beat This!: bar lines right | Beat This!: beats per bar |
|---|---|---|---|---|---|
| Bach prelude (piano) | 4/4 | 4% | **59%** | 0.71 | 4, right |
| Joplin rag (piano) | 2/4 | 76% | 73% | 0.82 | 2, right |
| Mozart quartet, Adagio | 4/4 | 0% | **43%** | 0.35 | 2 (half bars) |
| Telemann, two violins, counted in quarters | 6/4 | **83%** | 32% | 0.35 | wrong |
| Beethoven quartet, live Adagio, counted in eighths | 9/8 | 31% | 18% | 0.07 | wrong |
| Two violins and piano (the score read from pages) | 4/4 | 19% | 21% | 0.29 | 2 (half bars) |

[Beat This!](https://github.com/CPJKU/beat_this) (Foscarin, Schlüter and Widmer, 2024; MIT) is a beat and bar tracker trained across many styles; `scripts/run_beats.py` runs it from `tools/beat_this/` in the instrument-aware model's environment. It settles the piano pieces, meter included, and fails where the old finder fails: slow, freely played strings. Neither is reliable enough yet to put bar lines into every score unattended, so the scores written here are drafts whose bar lines need checking wherever the music is slow or free.

</details>

<details>
<summary>From detected pitches to readable parts</summary>

`scripts/duet.py` writes two files: `score.musicxml`, meant to be read and played, and `duet.musicxml`, the same engraving with the doubted notes coloured. `scripts/ensemble.py` does the same for any mix of strings and piano the instrument-aware model heard, with a staff for each string player and two for the piano: a violin sonata comes out as violin, right hand and left hand, a piano piece as two staves, a quartet as four. How many string players there are is best said with `--strings`; the guess from how many bowed notes sound together separates one violin (two notes at once for 1 to 19% of the time in seven sonata movements) from two (41%) and from a quartet, and is wrong on a reverberant recording of two violins, whose notes ring on over each other. What separates a playable score from a list of notes is decided by stated rules (`scripts/score.py`), each checked where an answer exists.

The beat tracker's marks are first made into a steady pulse. A tracker that reports only the beats it is sure of leaves beats out where the music is quiet or free, and on one song marked every pulse, every second and every third by turns; the gaps between its marks are then whole multiples of one pulse, which is found, followed as the tempo drifts, and filled in. On five recordings with known beats the steady pulse stays in step with the true beat at least as long as the tracker's own marks or the plain beat finder on every one (the Telemann duet: 93% of the piece, against 32% and 83%; the Bach prelude 80%, against 62% and 35%), though on a freely played song with piano it is still only a third of the piece. Where the tracker itself mostly marked every second pulse, that spacing is taken as the beat and the pulse as its subdivision. The bar lines then follow the tracker's first-beats-of-the-bar through the piece instead of being counted from one starting point (`follow_bars`): counted, one beat gained or lost by the pulse puts every later bar line in the wrong place, and on a Beethoven sonata movement the bars slipped five times. A first-beat mark off a bar line costs one, moving the bar lines costs four, and where they move there is one bar of another length.

How the beats group, in twos or in threes and into bars of what length, was first read from the tracker's first-beats alone and is now read from the notes (`metre` in `scripts/score.py`). Music repeats its rhythm bar by bar, so the pattern of note starts inside each beat is compared with the pattern two, three, four, six, eight, nine and twelve beats later: a piece in three repeats best after three or nine beats, a piece in two after two or four, and the longer distances say whether a bar holds two, three or four beats. Where a bar starts is a separate question, answered by the tracker's first-beats and, at half their weight, by where the long notes, the low notes and the changes of harmony fall; on thirteen movements where the answer is not in doubt those accents alone found the printed first beat in eight to ten, against twelve for the tracker, which is why they only break ties. A longer bar is written only when its start is clear, meaning that the first-beats land on it at least twice as often as on any other placing, or that the accents do so clearly; otherwise the shorter bar is kept, since a 4/4 written as 2/4 reads correctly and a 4/4 with the bar line in the wrong half does not. The first version of this rule lengthened the bars wherever the rhythm repeated and put two movements wholly out of phase, which is what the clear-start test is for.

Where no tracker keeps the beat, a person can: `scripts/tap_along.html` is a page that plays the recording and takes one key for the first beat of a bar and another for the other beats, and its taps go to `duet.py --beats` in place of the tracker's marks. The taps are used as tapped, and every bar tap is a bar line, so a bar has as many beats as were tapped in it: a change of time signature, an upbeat or a bar stretched by a pause is written as tapped and nothing after it shifts. Moving each tap onto the nearest note start was tried on simulated taps (the true beats, 30 ms early on average and scattered by 40 ms) and brought them no closer to the true beat on any of three pieces, since in busy music the nearest note is often not the one on the beat; an error that size is well inside an eighth note anyway. With the printed score's own beats standing in for taps, Smoke Gets in Your Eyes comes out in 4/4 with 106 bars against the print's 103, and five of its six changes of key signature fall within a bar of the print's; with the tracker it is in 2/4 with 232.

Which note values a bar needs, and whether the beat divides in two or in three, are read from where the notes start (`grids_by_bar`). One grid for a whole piece, sixteenths of the beat, was the first rule and fails wherever the tempo or the figuration changes: sixteenths of a slow beat are too coarse for an Adagio's thirty-seconds, and a variation in triplets has no place on them. So each bar takes the grid under which its note starts are least surprising. A note is taken to sit on one of the grid's points, any of them equally likely, and to be played within a small scatter of it; or, one time in ten, to be no part of the rhythm at all (a wrong note, an ornament) and to fall anywhere. On a finer grid every note has more places it could have been, which counts against it, so a finer grid wins only where enough notes need it: about one in five at a slow tempo, and more and more as the grid step nears the scatter, where "between two grid points" stops meaning anything and stray notes would otherwise pass for fast ones. The scatter is not assumed: of five values between 15 and 65 ms the one that makes the whole piece least surprising is used, and it comes out at 15 to 20 ms for the piano recordings and 45 to 65 ms for a live string quartet and a freely played song, which is what measuring the notes against their printed places gives (12 to 25 ms, and 42 ms on a slow quartet). A bar changes grid only when that pays for more than a few notes, a bar in triplets must beat the best plain grid by a margin (without it, six bars of a Bach Allegro and twenty-one of a ballad came out in triplets; with it none and six, and the triplet variation of the Mozart set keeps its sixty), no grid is finer than sixteen notes a second, and where two note sources were cross-checked only the notes both wrote decide the grid, since a note from the other source keeps that source's timing. The beat divides in three when the bars' best three-way grids fit better in sum than their best two-way grids, which agrees with the print on 34 of the 37 movements with a printed score when the beats are right. Two of the other three are printed in twos and move in triplets almost throughout (the third of Dvořák's Romantic Pieces and the Adagio of a Telemann sonata), come out in 12/8 and 6/8, and read the same. The third is a real miss: Clair de lune, printed in 9/8 and full of duplets, is written in 3/4 with the beat in two, and its triplet bars then stand in the wrong places. The test this one replaces, quarters of a beat against sixths, missed one of five. Notes and rests are written so that the beats show: a note that starts between beats and runs into the next beat is two tied notes, and a rest never spans a beat it did not start on.

`scripts/render_score.sh` renders a score to PDF with MuseScore, which is how these rules were looked at as pages and not only counted.

Within a part for one melodic instrument a note ends where the next begins and two notes are a double stop only if they start together, a gap shorter than half a beat is not a rest, every part runs to the last bar, and a handful of stray notes on another instrument's track is not given staves. Key signatures are chosen per section: a change must save four seconds of out-of-key music. On six pieces with known keys that found every main key, the minor variation in a set of variations and all three stretches in a remote key in Smoke Gets in Your Eyes; it also marks tonal areas inside sonata movements that an editor would leave to accidentals (`--key-change-sec` raises the bar). Notes are spelled in their key and an accidental is printed only where the signature and the bar so far do not already say it, which took one song's violin parts from an accidental on a quarter of the notes to one on fewer than two in a hundred.

</details>

<details>
<summary>Where written rhythms differ from the printed score</summary>

The checks above ask whether a note is heard, at the right moment in seconds. A page is right only if the note also stands in the right place in its bar with the right value, so the written rhythm is now checked against the printed scores too (`scripts/eval_rhythm.py`; `scripts/score_metre.py` records where the bars and beats of each answer key are). The transcription is laid out exactly as it would be engraved, and every written note that is a note of the score is compared in three ways: its distance to the next note of its part, which asks nothing of the bar lines; its place in the bar; and its note value. A score written in halved or doubled values is not counted wrong for that.

Each is measured twice. "Beats right" lays the printed score's own beats and bar lines onto the recording, at the moments the transcribed notes on them sound, which is what a person tapping along would supply; it says how good the rules for note values are once the beats are settled. "Unattended" uses the beat tracker and the bar-length rule with nobody's help, and has two more columns for the bar lines alone: the share of printed bar lines that have a written bar line on them, and the share of written bar lines that fall on a printed one. A 4/4 written in 2/4 scores about 100% and 50% there, which separates a score in half bars from one whose bar lines are in the wrong place. A recording of a whole work is judged movement by movement (`--movements`).

| Recording | Printed in | Beats right: spacing | place in the bar | note value | Unattended: written in | spacing | place in the bar | printed bar lines found | written bar lines that are printed ones |
|---|---|---|---|---|---|---|---|---|---|
| Bach BWV 1017, Siciliano | 6/8 | 96% | 98% | 92% | 3/4, values doubled | 97% | 31% | 96% | 49% |
| Bach BWV 1017, second movement | 4/4 | 98% | 98% | 90% | 2/4 | 98% | 50% | 99% | 50% |
| Bach BWV 1017, fourth movement | 2/4 | 99% | 99% | 94% | 2/4 | 98% | 98% | 98% | 98% |
| Beethoven Op. 30 No. 2, first movement | 4/4 | 83% | 80% | 74% | 4/4 | 76% | 74% | 97% | 95% |
| Beethoven Op. 47 "Kreutzer", first movement | 2/2 and 3/4 | 72% | 73% | 63% | 4/4, values halved | 73% | 2% | 6% | 10% |
| Mozart K. 379, Adagio – Allegro | 3/4 and 2/4 | 77% | 69% | 58% | 3/8, values halved | 51% | 17% | 32% | 18% |
| Mozart K. 379, theme and variations | 2/4 | 82% | 81% | 72% | 4/4, values doubled | 73% | 66% | 80% | 68% |
| Bach prelude (piano) | 4/4 | 97% | 96% | 64% | 4/4 | 97% | 94% | 94% | 91% |
| Joplin rag (piano) | 2/4 | 99% | 99% | 85% | 2/4 | 99% | 96% | 99% | 100% |
| Mozart quartet K. 458, Adagio | 4/4 | 86% | 92% | 66% | 2/4, values doubled | 83% | 12% | 76% | 18% |
| Beethoven quartet Op. 18 No. 1, live Adagio | 9/8 | 64% | 61% | 54% | 3/4, values doubled | 64% | 12% | 53% | 17% |
| Telemann, canonic sonata no. 1, Vivace (two violins) | 6/4 | 70% | 80% | 54% | 3/8, values halved | 70% | 41% | 97% | 47% |
| Smoke Gets in Your Eyes (key read from pages) | 4/4 | 57% | 69% | 50% | 2/4 | 54% | 30% | 74% | 33% |
| Beethoven Op. 30 No. 2, finale | 4/4 | 88% | 80% | 68% | 2/4, values halved | 77% | 74% | 94% | 91% |
| Beethoven Op. 47 "Kreutzer", finale | 6/8 and 2/4 | 92% | 81% | 78% | 6/8, values halved | 86% | 26% | 28% | 53% |
| Dvořák, Romantic Pieces Op. 75, No. 1 | 4/4 | 78% | 87% | 53% | 4/4 | 81% | 89% | 96% | 93% |
| Dvořák, Romantic Pieces, No. 2 | 2/4 | 89% | 92% | 74% | 2/4 | 86% | 83% | 83% | 80% |
| Dvořák, Romantic Pieces, No. 3 | 4/4 | 92% | 95% | 79% | 2/4, values at two thirds | 45% | 20% | 99% | 97% |
| Dvořák, Romantic Pieces, No. 4 | 9/8 and 6/8 | 84% | 88% | 70% | 9/8 | 79% | 53% | 56% | 55% |
| Bach–Gounod, Ave Maria (violin and piano) | 4/4 | 97% | 97% | 66% | 4/4 | 92% | 81% | 82% | 76% |
| Telemann, canonic sonata no. 1 (another duo): Vivace | 6/4 | 72% | 81% | 54% | 3/4, values halved | 72% | 80% | 97% | 97% |
| Telemann, canonic sonata no. 1 (another duo): Adagio | 2/4 | 92% | 96% | 71% | 6/8, values tripled | 79% | 50% | 100% | 46% |
| Telemann, canonic sonata no. 1 (another duo): Allegro | 2/4 | 82% | 77% | 63% | 2/4 | 74% | 25% | 33% | 32% |
| Telemann, canonic sonata no. 2: Presto | 4/4 | 80% | 85% | 57% | 2/4, values halved | 48% | 31% | 32% | 27% |
| Telemann, canonic sonata no. 2: Largo | 3/4 | 81% | 76% | 65% | 3/4 | 78% | 74% | 93% | 89% |
| Telemann, canonic sonata no. 2: Vivace | 3/8 | 89% | 83% | 70% | 6/8 | 43% | 33% | 47% | 94% |
| Pachelbel, Canon (three violins and continuo) | 4/4 | 90% | 94% | 71% | 4/4, values doubled | 76% | 44% | 100% | 50% |
| Bach, concerto for two violins BWV 1043: Vivace | 4/4 | 89% | 92% | 67% | 2/4 | 88% | 47% | 96% | 45% |
| Bach, concerto for two violins BWV 1043: Largo ma non tanto | 12/8 | 80% | 85% | 57% | 3/8 | 77% | 8% | 47% | 12% |
| Bach, concerto for two violins BWV 1043: Allegro | 3/4 | 73% | 80% | 59% | 3/4 | 74% | 84% | 99% | 97% |
| Mozart quartet K. 421, first movement | 4/4 | 69% | 72% | 57% | 2/4 | 66% | 24% | 59% | 29% |
| Mozart quartet K. 465 "Dissonance", first movement | 4/4 and 3/4 | 84% | 88% | 70% | 4/4 | 68% | 73% | 80% | 74% |
| Beethoven quartet Op. 18 No. 4, first movement | 4/4 | 81% | 84% | 70% | 2/4 | 80% | 39% | 93% | 45% |
| Mozart, Eine kleine Nachtmusik, first movement (quartet) | 4/4 | 67% | 70% | 58% | 2/4 | 72% | 18% | 50% | 24% |
| Mozart piano sonata K. 545, first movement | 4/4 | 94% | 96% | 83% | 4/4 | 83% | 88% | 100% | 99% |
| Debussy, Clair de lune (piano) | 9/8 | 31% | 56% | 24% | 9/8 | 49% | 14% | 26% | 21% |
| Satie, Gymnopédie No. 1 (piano) | 3/4 | 100% | 100% | 55% | 3/4 | 38% | 48% | 67% | 68% |
| **Mean of 37** | | **83%** | **85%** | **66%** | | **74%** | **50%** | **75%** | **59%** |

With the beats right, **85%** of notes stand in the printed place in their bar and **83%** of the distances between notes are the printed ones, and the 24 movements added later, on which no rule was fitted, come out where the first thirteen did (82% and 85%, against 83% and 84%). On eleven of the 37, piano and strings alike, both are 90% or better. The low rows are Clair de lune, where the choice between twos and threes went wrong; Smoke Gets in Your Eyes, whose key was read from pages; the live quartet, where 45% of paired notes start more than a tenth of a second from their printed place; and two fast Mozart quartet movements at 67 to 72%, which have not been looked into yet. Note values are right less often (66%) because each staff is written as one layer: a held bass under moving notes is cut at the next note, and no rule about rests changes that (five were tried, all within a point); the Gymnopédie is the plain case, with every note in its printed place and 55% at the printed length.

The first thirteen rows differ a little from an earlier version of this table because the stand-in for a person's taps was wrong in slow, sparse music. The printed beats were smoothed over their thirteen nearest neighbours however far away those were, which in the Gymnopédie put them a tenth of a second off the notes they belong to and made the page look 22% right; smoothing only over neighbours within a beat gives 100%. Over all the recordings that moved the beats-right spacing from 75% to 80% and the place in the bar from 74% to 82%, and it is a correction to the measuring, not to the writing.

A grid per bar was compared with one grid for the whole piece before that correction, on the first thirteen: the single best grid for each piece gave 78% in the right place in the bar against 80%, and lost most where a movement changes pace (the Mozart Adagio and Allegro went from 58% of spacings as printed to 73% with a grid per bar, the variations from 41% to 80%). It is not a gain everywhere: on the two fast Beethoven movements a single grid of sixteenths did better (86% and 78% of spacings, against 80% and 67%), because bars with stray notes there choose a finer grid than the music has.

Unattended, the distances between notes are right less often (**74%**; 79% on the first thirteen) and the bar lines are the weak part: **50%** of notes are on the printed beat of the bar, **75%** of printed bar lines are found and **59%** of written bar lines are printed ones. In twelve of the 37 movements bar lines and bar length are both as printed (80% or better on both measures): the fast Bach and Beethoven movements, three of the four Dvořák pieces, the Mozart piano sonata, the rag, the prelude, the concerto's finale; three more are close behind. In seven the bar lines are found and the bars are half the printed length, which reads correctly and counts every second written line as wrong (the Pachelbel finds 100% of the printed bar lines with 50% of its own on them), and one 3/8 Vivace is written in 6/8, the same thing the other way round. The remaining fourteen are wrong in ways a player would notice. Slow movements are written with the subdivision as the beat, so that a bar is a quarter or a third of the printed one (the two quartet Adagios, the concerto's Largo). In the Kreutzer's first movement and finale and in two fast Telemann movements the bar lines sit between the printed ones for most of the piece (6 to 33% of printed lines found). Two Mozart quartet movements are in half bars that are in step with the print only about half the time. And Clair de lune and the Gymnopédie, slow and free, lose the beat itself, the first with 26% of bar lines found and the second with the right time signature and only 38% of spacings right.

Reading the bar length from the notes, described above, was measured like for like on the 31 recordings, each as one piece: notes on the printed beat of the bar went from 44.3% to **47.9%** and written bar lines that are printed ones from 53.0% to **56.8%**, with spacing, note values and printed bar lines found unchanged on average (73.5 to 73.4, 63.3 to 63.0, 74.2 to 74.2). The gains are single pieces put right: the Ave Maria from 2/4 to its 4/4 (40% to 81% in the right place in the bar), the fourth Dvořák piece from 3/4 to its 9/8 (25% to 53%), the Telemann Vivace from 22% to 41%, the Siciliano from 20% to 31%. No recording lost more than a fraction of a point on place in the bar, though two found fewer of the printed bar lines in their longer bars (that Dvořák piece, 83% to 58%, and Clair de lune, 54% to 24%), and the quartets and the long movements hardly moved. The rule was shaped while looking at these same recordings, so the gain is in-sample and the next batch of pieces is its real test. Earlier, following the tracker's first-beats in place of counting had raised place in the bar from 35% to 45% on the first thirteen.

What is still unsolved is therefore narrower than "bar lines": which level of the pulse is the beat in a slow movement, where the bar starts when neither the tracker nor the accents are clear, and a piece that changes metre, since one bar length and one division are chosen for a whole recording. `scripts/tap_along.html` settles all three by hand for anyone willing to tap along once; without that, the bar lines of slow or free music are the first thing to check in a draft.

In making the answer keys one more thing had to be put right: the rag's key begins with an upbeat of an eighth, without which every note of it counted as half a beat off.

</details>

<details>
<summary>Part crossings, stereo placement and other sources of error</summary>

Telling the two players apart is the weak point, and what helps depends on the recording. In mono, nothing in the pitches says which violin is playing when one of them plays alone: on a piece with a full score to check against, the two violins' solo passages sat in practically the same range, and the best possible pitch cut-off placed 57% of those notes correctly. A stereo recording can carry the answer in where each player sits. When the notes of a recording are spread widely between left and right, the parts are divided by side instead, which on that piece (two violins about 7 dB apart, with piano) placed 83% of violin notes in the right part against 62% for pitch movement; mixing the two kinds of evidence did worse than position alone, because the piano's notes pull the pitch-based logic around. The spread that triggers this was set from three recordings and `--no-stereo` turns it off. For mono recordings a `--solo` hint for passages you know are one player, and a `--roles` mode that divides the music into a sustained line and a moving line, are the workarounds; the roles mode suits pieces where each player keeps a role for a whole phrase and scored worse than the plain split on the piece above, where the pattern changes almost every bar. A relative version was tried and dropped: each part remembered the typical length of its recent notes, so that a note went to the part whose recent notes it resembled and roles could change only after a rest. It moved the right-player share on the two-violin benchmark from 85.0% to 85.7%, lowered it from 74.6% to 72.0% on the piece with piano when split by pitch alone, and did not make the roles on the mono duet any steadier.

Where the parts go wrong was measured on Smoke Gets in Your Eyes, the one two-violin piece with an answer key by part, using the instrument-aware model's notes:

| When | Split by position and line (the recording is stereo) | Split by line only (as for a mono recording) |
|---|---|---|
| One violin alone | 92% | 55% |
| Both play, in their usual order | 95% | 92% |
| Both play in octaves | 73% | 73% |
| Both play in unison | 62% | 62% |

In stereo nearly every error was a single note dropped into the wrong part, after which the line carried on where it belonged. So a lone note no longer interrupts a line: a note with nothing else of its part within a second, while the other part's line runs on both sides of it and that part is free at that moment, is moved into the other part (`heal_lines` in `scripts/duet.py`). That raised the share of violin notes in the right part from 89.9% to 91.9% and cut the breaks in the second violin's line from 24 to 16, and left the two-violin benchmark unchanged (85.0% and 84.9%). A first version that let a note move into a part still sounding for up to half its length made false chords and was tightened to the splitter's own rule, that two notes overlapping by more than 0.15 s are two notes at once. In mono the remaining problem is different: when one violin plays alone nothing in a mono recording says which, and the split is right only about half the time there. Five ways of deciding it were tested on the answer keys and none worked. Of the musical rules (the player who just played carries on, the player who plays next, the player whose register is nearer, solos alternate), the best (the other player takes over) was right for 18 of 28 solo passages. The tone of the two violins, averaged over the whole passage and learned from the stretches where both play, placed 54% of solo notes right on Smoke Gets in Your Eyes against 56% before, and lowered the benchmark from 84.9% to 84.1%. Writing each solo passage whole in the part that already held most of it made the lines read better but lowered accuracy on both. So this is left to someone who knows the piece: `--solo 0-13:1,95-102:2` gives time ranges where one violin plays alone and, after the colon, which one, and these hints are applied after every automatic rule so that none undoes them. A unison is the other weak spot, since the transcription has one note where two players play it. In a stereo recording such a note might be expected to sit half way between the two players, and that was checked on Smoke Gets in Your Eyes: the first violin's notes lie 3.5 dB to the left on average and the second's 4.3 dB to the right, but the eighteen notes the score gives to both are spread from 6.8 dB left to 3.6 dB right, as widely as either violin's own, and a band in the middle would hold about nine single-violin notes for every unison. So no rule writes a note into both parts; unisons are 3% of the violin notes of that piece.

Chords inside a single part are kept when the notes are held together, but the benchmark players never play double stops, so that behaviour is unmeasured. Recordings with a piano remain a poor fit for the duet path, because the piano's notes end up in the violin parts: on the piece above fewer than one written note in five is a violin note. Telling struck notes from bowed ones note by note reached 69% against 59% for guessing, which is not enough to filter on. `--check-overtones` removes notes the recording says are only an overtone of a lower note, a small gain with piano and a net loss on two violins alone, where it costs about five points on the upper note of an octave. Notes inside a chord are found about half as often as single notes.

The pop path has no ground truth behind it yet. Sung melodies and bass lines come out as single lines with a confidence score per note; spoken or rapped passages are flagged as unclear and drawn with x noteheads, since their pitches are guesses. Off-scale notes are moved a semitone onto the song's scale unless `--no-autotune` is given. Chord roots are stable from bar to bar, while major versus minor is not reliable.

</details>

<details>
<summary>Using tone color to flag uncertain notes</summary>

The duet tool also asks a question that does not depend on pitch movement: which violin does this note sound like? It learns each instrument's tone from the passages where both play at once, with no labels, and compares that opinion with the split. On the benchmark the split is right for 90% of notes where the two opinions agree and 71% where they disagree, so disagreements are coloured red in the MusicXML as the places to check by ear first. Using tone to overrule the split, rather than to flag it, did not help: 88.6% against 88.8% without it (`scripts/tone_experiment.py`).

</details>

<details>
<summary>Comparing a transcription with a reference score</summary>

`scripts/eval_urmp.py` reproduces the table above (the `merge_held` variant is the default pipeline) from a local copy of the URMP pieces that contain two violins, and reports the same figures broken down by note length, loudness and interval, which is how each setting was chosen. `scripts/eval_score.py` compares a transcription with sheet music in MusicXML or MIDI by stretching the score onto the recording's timing, and with `--partial` it accepts a score that covers only part of the recording. On four benchmark pieces its alignment puts 90% of notes within 150 ms of the annotated onset (median 49 ms), and its found-rate came out 2 to 7 points below the annotation-based figure on three of them and about 20 below on the fourth, so read its numbers as a lower bound.

</details>

<details>
<summary>Building a reference from scanned sheet music</summary>

When a score exists, it is a better reference than any annotation made by ear, so there is a path from page images to a table of notes. `scripts/build_score_dataset.sh` takes a PDF or a folder of page images, reads the pages several at a time with the [oemer](https://github.com/BreezeWhite/oemer) score reader, joins the pages into one score with a named part per staff, and, given a recording, places every note on that recording's clock.

```bash
scripts/build_score_dataset.sh score.pdf my_piece --layout "Violin 1,Violin 2,Piano,Piano" --audio recording.wav
```

Each piece ends up in `datasets/my_piece/` as the page images, the reader's output per page, a `score.mid`, a `notes_score.csv` (part, measure, beat, duration, pitch) and a `notes_aligned.csv` (part, start, end, pitch), the last in the same shape as the URMP annotations. The reader runs in its own environment (`.venv_omr`) because it needs older versions of NumPy and OpenCV than the rest. The reader decides which staves belong together from the barlines that cross them, so a system that is one long measure, with no barline inside it, comes out scrambled; `scripts/helper_barlines.py` finds such systems and draws one extra barline at the emptiest column near the middle, and the two halves are merged back when the pages are joined. On the fifteen-page test score that turned five unreadable pages into fifteen joined ones. A page whose staves still cannot be placed is skipped and listed in `score_meta.json`, never guessed at. Rhythms are the weak part of what it reads, with roughly six bars in ten adding up to a full measure on a clean engraving, and nothing is hand-checked, so treat the result as a draft reference until someone has looked it over.

Key signatures are put right while the pages are joined, by the rules a player reads by and from the notation alone, so that the recording stays free to test the result. The reader keeps one running signature and changes it whenever a measure opens with sharps or flats in every staff it is looking at, which goes wrong in three ways. The courtesy signature printed after the last barline of a line, announcing a change, comes out as one more measure; a last measure that holds a signature and no notes in any staff of the system is dropped. The staves of one system must share a signature, so where the count differs between them the one that continues the previous line wins. And a change inside a line counts only if every staff shows it at the same measure, taking its value from the clean signature at the start of the next line, because the cancelling naturals printed at the change spoil the count there. On the fifteen-page test score, which moves between four flats and four sharps three times, that removed three false measures and respelled 13 notes, and the recording is louder at the new pitch than the old for 10 of the 13 (a median of 6.8 dB, against 4.4 dB for untouched notes compared with a semitone away). A fourth rule did not survive that test: a change that only some staves show was first treated as a misreading and its measure respelled, and the recording preferred the reader's spelling for 15 of those 17 notes. The marks were real accidentals on the first notes of the measure, which hold to the barline, so that measure is now kept as read and only the measures after it return to the signature in force. All of this moves little: key signatures account for about one note in two hundred of this answer key, and the share of its notes that either note source confirms stays at 66%. `--no-key-repair` keeps the reader's signatures, and every decision is listed in `score_meta.json`.

Rhythm is repaired the same way. The reader often misjudges a note's length, and every note after it in that staff's bar is then displaced, so that notes appear beyond the barline (a 4/4 bar read as 4½ or 5 beats). A staff's bar whose notes run past the barline is stretched to fit. A cleverer rule was tried first, choosing the single length correction (a dot added or lost, a value halved or doubled, a triplet) that lines the bar up with the other staves of the same bar where those add up; on the notes it moved, the recording agreed less often than with the plain stretch (44% against 46% found by the instrument-aware model). On Smoke Gets in Your Eyes, the fifteen-page test score, the stretch touched 90 staff-bars, raised the share of bars that add up from 61% to 86%, and raised the instrument-aware model's measured recall and precision there from 60.7% and 63.1% to 65.4% and 68.1%, with the chance level unchanged: the transcription had been better than the old answer key could show. `--no-rhythm-repair` keeps the reader's rhythms, and each stretched bar is listed in `score_meta.json`.

</details>

<details>
<summary>Script directory and experimental models</summary>

- `scripts/amt.py` holds the shared pieces: pitch tracking and note cutting for single lines, the multi-note detector, beat grid, chords, drums, MIDI and MusicXML export.
- `scripts/pop.py` and `scripts/run_pop.sh` are the pop path.
- `scripts/duet.py` is the two-instrument path, including the part splitter.
- `scripts/score.py` writes the playable score: steady pulse, metre, bar lines, the grid of each bar, note values, key signatures and spelling.
- `scripts/ensemble.py` writes a score with a staff for each string player and two for the piano.
- `scripts/eval_rhythm.py` checks the written rhythm and the bar lines against a printed score (`--movements` judges each movement of a whole work separately), and `scripts/score_metre.py` records where an answer key's bars and beats are.
- `scripts/tap_along.html` takes a person's taps for beats and bars, and `scripts/render_score.sh` renders a score to PDF with MuseScore.
- `scripts/run_yourmt3.py` runs the instrument-aware model whose output `duet.py` can take in place of its own detector.
- `scripts/run_beats.py` runs the Beat This! beat and bar tracker.
- `scripts/eval_urmp.py`, `scripts/eval_score.py` and `scripts/eval_ensemble.py` are the checkers: against the benchmark's annotations, against a score read from pages, and against a machine-readable score for any number of players.
- `scripts/eval_detectors.py` gives recall and precision for both note sources on one recording, and for the notes they agree and disagree on.
- `scripts/eval_parts.py` scores a transcription instrument by instrument and by register against a score with named parts, and `scripts/join_scores.py` builds such a score from published files, several movements end to end if need be.
- `scripts/run_vocal.py` runs two published models for unaccompanied vocal ensembles (Cuesta, McFee and Gómez, 2020; Cuesta and Gómez, 2022; both MIT) from their own repositories under `tools/`, in a separate environment (`.venv_vocal`). On the chorale above it found 80% of the notes with 62% of what it wrote in the score, against 41 to 52% and 40% for the two note sources used elsewhere here. It is a first test on one recording and is not wired into the other tools.
- `scripts/build_score_dataset.sh`, `scripts/helper_barlines.py`, `scripts/omr_stitch.py` and `scripts/align_dataset.py` are the sheet-music path.
- `scripts/tone_experiment.py` is the tone experiment behind the second opinion, `scripts/rearticulation_experiment.py` the one behind the held-note check, and `scripts/instrument_experiment.py` an attempt to tell struck notes from bowed ones that did not work well enough to use (69% against 59% for guessing).
- `scripts/plot_line.py` and `scripts/probe_stereo.py` are small diagnostics.

No audio, stems, scores or transcriptions of commercial recordings are included.

</details>
