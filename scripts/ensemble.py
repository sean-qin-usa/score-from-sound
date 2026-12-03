"""Write a recording as a score with a staff for each instrument: strings and piano.

The notes come from the instrument-aware model (scripts/run_yourmt3.py), which has already
said which notes are bowed and which are the piano's. What is decided here:

  which instruments   a family with fewer than 30 notes, or 3% of all notes, is not one of this
                      piece's instruments: its notes are the main family's, written by the
                      model on the wrong track, and are kept there as doubted notes
  how many strings    --strings N, or a guess from how many bowed notes sound together
                      (number_of_lines). One line is a violin sonata's violin; two are divided as
                      in scripts/duet.py; three or more by following each line within its
                      instrument's range (duet.split_voices)
  the piano           divided between the hands (duet.split_hands)
  clefs               by where each part lies: treble, alto (a viola) or bass

Beats and bar lines come from a person's taps or a beat tracker (--beats), as in duet.py, and
the page is written by scripts/score.py.

usage: python -I scripts/ensemble.py <recording> <model.mid> <out_dir> [--beats beats.json]
           [--strings N] [--cross-check] [--title "..."]
Writes score.musicxml (to play from), marked.musicxml (the doubted notes in blue),
performance.mid, check.wav (recording left, transcription right) and report.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amt  # noqa: E402
import duet  # noqa: E402

QUARTET_FLOORS = {1: ["G3"], 2: ["G3", "G3"], 3: ["G3", "C3", "C2"], 4: ["G3", "G3", "C3", "C2"]}
QUARTET_NAMES = {1: ["Violin"], 2: ["Violin 1", "Violin 2"], 3: ["Violin", "Viola", "Cello"], 4: ["Violin 1", "Violin 2", "Viola", "Cello"]}


def number_of_lines(notes, share=0.3):
    """How many players a family's notes need: the largest number of notes sounding together
    for at least `share` of the time that any sound. One violin's double stops are brief (two
    or more notes for 1 to 19% of the time in seven sonata movements); two violins play
    together much of the time (41% in a canon), a quartet in threes and fours (71 to 73%).
    It is a guess to be overruled with --strings: in a reverberant recording of two violins
    the notes ring on over each other and it says three."""
    profile = amt.polyphony_profile(notes)
    counts = [profile.get(k, 0.0) for k in (1, 2, 3, 4)]
    counts[3] += profile.get("5+", 0.0)
    at_least = np.cumsum(counts[::-1])[::-1]  # share of the time with k or more notes
    return max([k + 1 for k in range(4) if at_least[k] >= share] or [1])


def clef_for(notes):
    middle = float(np.median([n.pitch for n in notes])) if notes else 67.0
    return "treble" if middle >= 62 else "alto" if middle >= 53 else "bass"


def staves(model_mid, audio=None, strings=None):
    """([(name, clef, notes, one_line)], what was decided) from the model's MIDI file."""
    bowed, _, labels = duet.notes_from_midi(model_mid, "strings")
    piano, _, _ = duet.notes_from_midi(model_mid, "piano")
    import pretty_midi

    other = [amt.Note(n.start, n.end, n.pitch, n.velocity / 127) for inst in pretty_midi.PrettyMIDI(str(model_mid)).instruments if not inst.is_drum and not (40 <= inst.program < 56 or inst.program < 8) for n in inst.notes]
    total = len(bowed) + len(piano) + len(other)
    enough = max(30, 0.03 * total)
    decided = {"tracks_in_file": labels}
    families = {"strings": bowed, "piano": piano}
    main = max(families, key=lambda k: len(families[k]))
    strays = list(other)
    for name in families:
        if name != main and len(families[name]) < enough:
            strays += families[name]
            families[name] = []
    for n in strays:
        n.seen = 0.5  # the model itself put it on a track this piece does not have
    families[main] = sorted(families[main] + strays, key=lambda n: n.start)
    decided["notes_moved_from_tracks_too_small_to_be_an_instrument"] = len(strays)
    out = []
    if families["strings"]:
        n_lines = strings or number_of_lines(families["strings"])
        decided["string_parts"] = n_lines
        decided["share_of_time_by_notes_sounding_in_the_strings"] = {str(k): round(v, 3) for k, v in amt.polyphony_profile(families["strings"]).items()}
        names = QUARTET_NAMES.get(n_lines, ["Strings %d" % (i + 1) for i in range(n_lines)])
        if n_lines == 1:
            lines = [families["strings"]]
        elif n_lines == 2 and audio is not None:
            A, B, how = duet.split_parts(families["strings"], audio, clean=True)
            if np.mean([n.pitch for n in A] or [0]) < np.mean([n.pitch for n in B] or [0]):
                A, B = B, A
            A, B = duet.trim_tails(A), duet.trim_tails(B)
            duet.heal_lines(A, B)
            lines = [sorted(A, key=lambda n: n.start), sorted(B, key=lambda n: n.start)]
            decided["how_the_two_strings_were_split"] = how
        else:
            floors = [duet.note_number(x) for x in QUARTET_FLOORS.get(n_lines, ["C2"] * n_lines)]
            lines = duet.split_voices(list(families["strings"]), n_lines, floors)
        out += [(name, clef_for(line), line, True) for name, line in zip(names, lines)]
    if families["piano"]:
        left, right = duet.split_hands(families["piano"])
        out += [("Piano, right hand", "treble", right, False), ("Piano, left hand", "bass", left, False)]
    decided["staves"] = {name: len(notes) for name, _, notes, _ in out}
    return out, decided


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("model_notes")
    ap.add_argument("out")
    ap.add_argument("--beats", default=None, help="a person's taps from scripts/tap_along.html, or a beat tracker's marks from scripts/run_beats.py")
    ap.add_argument("--strings", type=int, default=None, help="how many string players; found from the notes when not given")
    ap.add_argument("--cross-check", action="store_true", help="also run the built-in detector and mark every note it did not write as doubted")
    ap.add_argument("--key-change-sec", type=float, default=4.0)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    y = amt.load_mono(args.audio)
    parts, report = staves(args.model_notes, args.audio, args.strings)
    everything = [n for _, _, notes, _ in parts for n in notes]
    if args.cross_check:
        plain = amt.merge_held(amt.poly_notes(args.audio, fmin=60.0, fmax=4200.0, min_ms=58), y)
        doubted = {id(n) for n in everything if n.seen < 1.0}
        duet.cross_check(everything, plain)
        for n in everything:
            if id(n) in doubted:
                n.seen = 0.5
        report["notes_only_the_model_wrote"] = round(sum(n.seen < 1.0 for n in everything) / max(len(everything), 1), 3)

    import score as score_writer

    beats, bpm, _ = amt.beat_grid(y)
    downbeats, tapped, source = None, False, "plain beat finder, four beats to the bar assumed"
    if args.beats:
        found = json.loads(Path(args.beats).read_text())
        beats, downbeats, tapped = np.array(found["beats"]), np.array(found["downbeats"]), found.get("source") == "taps"
        source = found.get("described_as", "a person's taps") if tapped else "beat tracker"
    report["score"] = score_writer.write(out / "score.musicxml", parts, beats, downbeats, key_change_sec=args.key_change_sec, title=args.title, taps=tapped)
    report["score"]["beats_from"] = source
    score_writer.write(out / "marked.musicxml", parts, beats, downbeats, key_change_sec=args.key_change_sec, marks=True, title=args.title, taps=tapped)
    amt.write_midi(out / "performance.mid", [(name, 0 if name.startswith("Piano") else 40, notes) for name, _, notes, _ in parts], bpm)
    amt.write_check(out / "check.wav", y, everything)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
