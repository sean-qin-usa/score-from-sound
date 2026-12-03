"""Score a transcription instrument by instrument against a score with named parts.

For a piece such as a violin sonata the questions are separate ones: is each instrument's
note heard at all, and is it given to the right instrument? For every part of the score
(a part whose name contains "piano" is a piano part, any other a string part) this reports

  found                 its notes written on the right instrument's track
  on the other track    its notes written, but on the other instrument's track
  heard by the detector its notes among the built-in detector's (which names no instrument)
  by register           the first of these again, by how high the note is

and for each of the transcription's tracks, how many of its notes are that instrument's notes
in the score, the other instrument's, or nobody's. That count pairs notes one to one, so a
trill the score writes as one note, a tremolo with one stroke more or fewer, or a note half a
second off all count against the track although every pitch is right. The last figures
therefore ask only whether the pitch was sounding in the score at that moment: in the track's
own parts, only in the other instrument's, or nowhere (a wrong note in the plain sense).

usage: python -I scripts/eval_parts.py <score.mid> <recording> <model.mid> [--tol 0.3] [--transpose auto] [--out report.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amt  # noqa: E402
import duet  # noqa: E402
import eval_ensemble  # noqa: E402
import eval_urmp  # noqa: E402

REGISTERS = [("below G3", 0, 55), ("G3-B3", 55, 60), ("C4-B4", 60, 72), ("C5-B5", 72, 84), ("C6 and up", 84, 128)]


def family(name):
    return "piano" if "piano" in name.lower() else "strings"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score")
    ap.add_argument("audio")
    ap.add_argument("model_notes")
    ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--transpose", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    parts, _, heard, y, info = eval_ensemble.line_up(args.score, args.audio, args.transpose)
    placed = info.pop("placed")
    tracks = {}
    tracks["strings"], rest, labels = duet.notes_from_midi(args.model_notes, "strings")
    tracks["piano"], _, _ = duet.notes_from_midi(args.model_notes, "piano")
    plain = amt.merge_held(list(heard), y)
    eval_urmp.TOL = args.tol

    def rows(notes):
        return sorted((dict(start=s, end=e, pitch=p) for s, e, p, _ in notes), key=lambda g: g["start"])

    def found(truth, est):
        return {r for r, _ in eval_urmp.match(truth, est)}

    report = {**info, "tracks_in_transcription": labels, "parts": {}, "tracks": {}}
    by_family = {"strings": [], "piano": []}
    for name, notes in placed:
        t = rows(notes)
        by_family[family(name)] += t
        own, other = family(name), "piano" if family(name) == "strings" else "strings"
        right, wrong, det = found(t, tracks[own]), found(t, tracks[other]), found(t, plain)
        shifted = float(np.mean([len(found([dict(g, start=g["start"] + d, end=g["end"] + d) for g in t], tracks[own])) for d in (5.0, -5.0, 9.0)])) / max(len(t), 1)
        reg = {}
        for label, lo, hi in REGISTERS:
            idx = [i for i, g in enumerate(t) if lo <= g["pitch"] < hi]
            if idx:
                reg[label] = {"notes": len(idx), "found": round(float(np.mean([i in right for i in idx])), 3), "on_the_other_track_only": round(float(np.mean([i in wrong and i not in right for i in idx])), 3), "heard_by_the_detector": round(float(np.mean([i in det for i in idx])), 3)}
        report["parts"][name] = {
            "notes": len(t),
            "found": round(len(right) / max(len(t), 1), 3),
            "found_by_chance": round(shifted, 3),
            "on_the_other_track_only": round(len(wrong - right) / max(len(t), 1), 3),
            "heard_by_the_detector": round(len(det) / max(len(t), 1), 3),
            "found_by_neither_track_nor_detector": round(1 - len(right | wrong | det) / max(len(t), 1), 3),
            "by_register": reg,
        }
    for fam, est in tracks.items():
        own = sorted(by_family[fam], key=lambda g: g["start"])
        other = sorted(by_family["piano" if fam == "strings" else "strings"], key=lambda g: g["start"])
        mine = {e for _, e in eval_urmp.match(own, est)}
        theirs = {e for _, e in eval_urmp.match(other, est)} - mine
        n = max(len(est), 1)

        def sounding(group):
            spans = {}
            for g in group:
                spans.setdefault(g["pitch"], []).append((g["start"] - args.tol, g["end"]))
            return np.array([any(a <= x.start < b for a, b in spans.get(x.pitch, ())) for x in est], dtype=bool)

        here, there = sounding(own), sounding(other)
        report["tracks"][fam] = {
            "notes": len(est),
            "recall_of_its_parts": round(len(mine) / max(len(own), 1), 3),
            "in_its_own_parts": round(len(mine) / n, 3),
            "in_the_other_instruments_parts": round(len(theirs) / n, 3),
            "in_no_part": round(1 - len(mine | theirs) / n, 3),
            "pitch_sounding_in_its_own_parts": round(float(here.sum()) / n, 3),
            "pitch_sounding_only_in_the_other_instruments": round(float((there & ~here).sum()) / n, 3),
            "pitch_sounding_nowhere_in_the_score": round(float((~here & ~there).sum()) / n, 3),
        }
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
