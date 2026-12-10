"""Say where the bars and beats of an answer key are, so that written rhythm can be checked.

An answer key (score.mid, made by scripts/join_scores.py or converted from a score) keeps
only when each note starts and ends on a nominal clock. This writes metre.json beside it:

  quarters     pairs (seconds on the key's clock, quarter notes from the start), to be joined
               by straight lines
  signatures   (quarter note at which a bar under this time signature begins, "6/8"); the bars
               run on from there until the next entry. A piece that opens with an upbeat of
               one quarter in 4/4 is "1:4/4". With --from, "f2+0:3/4" counts from the start
               of the second source file

The time signatures are stated by whoever builds the key, from the printed score: the files
do not always carry them (and never say where the first full bar begins).

usage: python -I scripts/score_metre.py <score.mid> --signatures 0:4/4 [--quarter-sec 1.0]
       python -I scripts/score_metre.py <score.mid> --signatures 0:2/4 98:3/4 --from intro.mid allegro.mid
With --from, the quarter notes are read from the published files the key was joined from
(their own tempo marks), each fitted to the stretch of the key it became (for three files or
more, the stretches are read from the joined.json that scripts/join_scores.py leaves).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pretty_midi


def beat_length(numerator, denominator):
    """Quarter notes in one beat: a dotted quarter in 6/8, 9/8 and 12/8, a dotted half in 6/4, a half note in 2/2."""
    if numerator % 3 == 0 and numerator > 3:
        return 12.0 / denominator
    return 4.0 / denominator


class Metre:
    """Read metre.json and answer, for a time on the key's clock: which quarter note, where
    in the bar, how long the bar and the beat are."""

    def __init__(self, path):
        d = json.loads(Path(path).read_text())
        self.sec, self.q = (np.array(x, float) for x in zip(*d["quarters"]))
        self.signatures = []
        for at, sig in d["signatures"]:
            num, den = (int(x) for x in sig.split("/"))
            self.signatures.append((float(at), num * 4.0 / den, beat_length(num, den), sig))

    def quarter(self, sec):
        slope = (self.q[-1] - self.q[-2]) / (self.sec[-1] - self.sec[-2])
        return np.where(np.asarray(sec) > self.sec[-1], self.q[-1] + (np.asarray(sec) - self.sec[-1]) * slope, np.interp(sec, self.sec, self.q))

    def seconds(self, quarter):
        return np.interp(quarter, self.q, self.sec)

    def place(self, quarter):
        """(position in the bar, bar length, beat length, time signature, bar start), in quarter notes."""
        k = max([i for i, s in enumerate(self.signatures) if quarter >= s[0] - 1e-6] or [0])
        at, bar, beat, sig = self.signatures[k]
        pos = (quarter - at) % bar
        if bar - pos < 1e-6:
            pos = 0.0
        return pos, bar, beat, sig, quarter - pos

    def bar_starts(self, lo, hi):
        """Quarter-note positions of every bar line between lo and hi."""
        out = []
        for k, (at, bar, _, _) in enumerate(self.signatures):
            end = self.signatures[k + 1][0] if k + 1 < len(self.signatures) else hi
            first = at if k else at - bar * np.ceil((at - lo) / bar)
            out += [x for x in np.arange(first, end - 1e-6, bar) if lo - 1e-6 <= x <= hi]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score")
    ap.add_argument("--signatures", nargs="+", required=True, help="quarter:signature, e.g. 0:3/4 54:2/2")
    ap.add_argument("--quarter-sec", type=float, default=1.0, help="seconds per quarter note on the key's clock, when it is the same throughout")
    ap.add_argument("--from", dest="sources", nargs="+", default=None, help="the published files the key was joined from, in order")
    args = ap.parse_args()
    key = pretty_midi.PrettyMIDI(args.score)
    end = key.get_end_time()
    if args.sources:
        files = [pretty_midi.PrettyMIDI(f) for f in args.sources]
        ends = [max(n.end for i in pm.instruments for n in i.notes) for pm in files]
        scales = [1.0] + ([(end - ends[0]) / ends[1]] if len(files) == 2 else [])
        if len(files) > 2:  # the length each file was given cannot be told from the key alone
            kept = Path(args.score).with_name("joined.json")
            if not kept.exists():
                sys.exit("more than two source files: their lengths in the key are read from joined.json, which scripts/join_scores.py writes beside it")
            scales = json.loads(kept.read_text())["lengths_relative_to_the_first"]
            if len(scales) != len(files) or abs(sum(e * k for e, k in zip(ends, scales)) - end) > 0.5:
                sys.exit("joined.json does not describe these source files")
        pairs, at, q0, file_starts = [], 0.0, 0.0, []
        for pm, e, k in zip(files, ends, scales):
            file_starts.append(q0)
            marks = sorted(set([0.0, e] + [float(t) for t in pm.get_tempo_changes()[0] if t < e]))
            pairs += [(at + t * k, q0 + pm.time_to_tick(t) / pm.resolution) for t in marks]
            at, q0 = at + e * k, q0 + pm.time_to_tick(e) / pm.resolution
        pairs = [p for i, p in enumerate(pairs) if i == 0 or p[0] > pairs[i - 1][0] + 1e-9]
    else:
        pairs, file_starts = [(0.0, 0.0), (end, end / args.quarter_sec)], [0.0]

    def position(text):
        if text.startswith("f"):
            k, _, rest = text[1:].partition("+")
            return file_starts[int(k) - 1] + float(rest)
        return float(text)

    sigs = [[round(position(s.split(":")[0]), 4), s.split(":")[1]] for s in args.signatures]
    out = Path(args.score).with_name("metre.json")
    out.write_text(json.dumps({"quarters": [[round(a, 4), round(b, 4)] for a, b in pairs], "signatures": sigs}, indent=1))
    # a check a reader can make at a glance: where in the bar the notes start
    m = Metre(out)
    starts = [n.start for i in key.instruments for n in i.notes]
    where = Counter()
    for q in m.quarter(np.array(starts)):
        pos, bar, beat, sig, _ = m.place(float(q))
        where[(sig, round(pos * 2) / 2 % bar)] += 1
    for sig in dict.fromkeys(s[1] for s in sigs):
        row = sorted((b, n) for (s, b), n in where.items() if s == sig)
        print("%s: %d quarter notes, %s; note starts by quarter note of the bar: %s" % (out, round(pairs[-1][1]), sig, " ".join("%g:%d" % (b + 1, n) for b, n in row)))


if __name__ == "__main__":
    main()
