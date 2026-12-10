"""Make an answer key (score.mid with one named track per part) from published score files.

One movement is sometimes spread over several files (a slow introduction and the fast section
that follows), each written at its own nominal tempo, while the recording plays them in one
go. The files are laid end to end; with --audio, the length of each file after the first is
chosen, relative to the first, as the one at which the whole fits the recording best (the
fit is the layout cost of eval_score.layout_with_repeats on notes heard by the built-in
detector, with the files moved to the recording's pitch first: an edition printed an octave
away, or a recording at Baroque pitch, would otherwise fit no length better than another).
The lengths chosen are kept in joined.json beside the key, for scripts/score_metre.py.

usage: python -I scripts/join_scores.py <out.mid> --names "Violin,Piano right hand,Piano left hand"
           <in1.mid> [<in2.mid> ...] [--audio recording.wav]
The names are given to each file's tracks in order; a name containing "piano" is written as a
piano track, anything else as a violin track.
"""
import argparse
import json
import sys
from pathlib import Path

import pretty_midi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amt  # noqa: E402
import eval_ensemble  # noqa: E402
import eval_score  # noqa: E402

RATIOS = tuple(round(2 ** (k / 2), 3) for k in range(-6, 7))  # 1/8 to 8 in steps of the square root of two


def read(path, n_names):
    tracks = [sorted((n.start, n.end, n.pitch) for n in inst.notes) for inst in pretty_midi.PrettyMIDI(str(path)).instruments if inst.notes and not inst.is_drum]
    if len(tracks) != n_names:
        sys.exit("%s has %d tracks with notes, but %d names were given" % (path, len(tracks), n_names))
    return tracks


def joined(files, scales):
    """Tracks of all files laid end to end, file k stretched by scales[k]."""
    out, at = [[] for _ in files[0]], 0.0
    for tracks, k in zip(files, scales):
        for i, notes in enumerate(tracks):
            out[i] += [(at + s * k, at + e * k, p) for s, e, p in notes]
        at += k * max(e for notes in tracks for _, e, _ in notes)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--names", required=True)
    ap.add_argument("--audio", default=None)
    args = ap.parse_args()
    names = [x.strip() for x in args.names.split(",")]
    files = [read(f, len(names)) for f in args.inputs]
    scales = [1.0] * len(files)
    if len(files) > 1:
        if not args.audio:
            sys.exit("several score files need --audio to set their lengths against each other")
        heard = [(n.start, n.end, n.pitch) for n in amt.poly_notes(args.audio, fmin=60.0, fmax=4200.0, min_ms=58)]
        shift, fit, _ = eval_ensemble.find_transposition(list(zip(names, joined(files, scales))), heard)
        print("fitted %d semitones from the files' pitch (%.0f%% of the pitches then match)" % (shift, 100 * fit))
        for k in range(1, len(files)):
            costs = {}
            for r in RATIOS:
                trial = scales[:k] + [r] + scales[k + 1 :]
                _, costs[r] = eval_score.layout_with_repeats([(s, e, p + shift) for t in joined(files, trial) for s, e, p in t], heard)
            scales[k] = min(costs, key=costs.get)
            print("file %d: length relative to the first x%s (fit by length: %s)" % (k + 1, scales[k], {r: round(c, 3) for r, c in costs.items()}))
    pm = pretty_midi.PrettyMIDI(initial_tempo=60)
    for name, notes in zip(names, joined(files, scales)):
        inst = pretty_midi.Instrument(program=0 if "piano" in name.lower() else 40, name=name)
        inst.notes = [pretty_midi.Note(80, p, s, max(e, s + 0.02)) for s, e, p in notes]
        pm.instruments.append(inst)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pm.write(args.out)
    Path(args.out).with_name("joined.json").write_text(json.dumps({"files": [Path(f).name for f in args.inputs], "lengths_relative_to_the_first": scales}, indent=1))
    print("wrote", args.out, {name: len(notes) for name, notes in zip(names, joined(files, scales))})


if __name__ == "__main__":
    main()
