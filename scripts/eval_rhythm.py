"""Check the written rhythm of a transcription against the printed score.

The other checks ask whether a note is heard, at the right moment in seconds. A page is
right only if the note also stands in the right place in its bar with the right note value.
The answer key says where every bar and beat is (metre.json beside it, written by
scripts/score_metre.py); the transcription is laid out exactly as scripts/score.py would
engrave it (score.plan), and every written note that is a note of the score is compared:

  spacing as printed      the distance to the next note of its part, in note values. Asks
                          nothing of the bar lines or of where the beat is
  right place in the beat it falls on the beat, or the same fraction after it, as printed
  right place in the bar  it is on the same beat of the bar as printed
  note value as printed   it is written as long as printed

A score written in halved or doubled note values (a beat taken as a quarter where the print
has a half) reads differently but is not wrong, so all four are counted after scaling the
written values by the one factor that makes the spacings agree best; the factor is reported.

Each is given twice: with the beats a beat tracker found, and with the printed score's own
beats and bar lines laid onto the recording, which is what a person tapping along supplies.
The second says how good the rules for note values are once the beats are right. For the
tracker's beats the report also says how the written bar lines sit against the printed ones
(bar_lines): bars cut in half are a different thing from bar lines in the wrong places.

usage: python -I scripts/eval_rhythm.py <score.mid> <recording> <model.mid> [--beats beats.json]
           [--strings N] [--tol 0.3] [--transpose auto] [--movements] [--out report.json]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble  # noqa: E402
import eval_ensemble  # noqa: E402
import score  # noqa: E402
import score_metre  # noqa: E402

FACTORS = (0.25, 1 / 3, 0.5, 2 / 3, 1.0, 1.5, 2.0, 3.0, 4.0)
NEAR = 0.07  # quarter notes: closer than this is the same place


def truth_rows(parts, placed, metre, moved=()):
    """One row per played note of the score: when it sounds, which quarter note of the score
    it starts on and how many it lasts."""
    rows = []
    for (name, notes), (_, where) in zip(parts, placed):
        ends = {}
        for s, e, p in notes:
            ends.setdefault(round(s, 4), []).append((p, e))
        for start, end, pitch, s0 in where:
            if any(m["part"] == name and m["from_sec"] - 1.0 <= start <= m["to_sec"] + 1.0 for m in moved):
                continue  # this part of the score file is out of step with the others here: its printed place is not known
            same = ends.get(round(s0, 4), [])
            e0 = next((e for p, e in same if p == pitch), None) or next((e for p, e in same if (p - pitch) % 12 == 0), None)
            if e0 is None:
                continue
            q = float(metre.quarter(s0))
            rows.append(dict(start=start, end=end, pitch=pitch, part=name, q=q, value=float(metre.quarter(e0)) - q))
    return sorted(rows, key=lambda r: r["start"])


def with_places(rows, metre):
    """Add to each row where it stands in its bar: pos, bar and beat (quarter notes), sig."""
    for r in rows:
        r["pos"], r["bar"], r["beat"], r["sig"], _ = metre.place(r["q"])
    return rows


def pair(truth, notes, tol):
    """Pair score notes with transcribed notes of the same pitch, nearest in time first, each
    used once. (A pairing that only maximises the number of pairs may give a repeated note
    its neighbour, which is harmless when counting notes and wrong when comparing rhythm.)"""
    by_pitch = {}
    for j, n in enumerate(notes):
        by_pitch.setdefault(n.pitch, []).append((n.start, j))
    cand = []
    for i, r in enumerate(truth):
        cand += [(abs(t - r["start"]), i, j) for t, j in by_pitch.get(r["pitch"], ()) if abs(t - r["start"]) <= tol]
    used_i, used_j, out = set(), set(), []
    for _, i, j in sorted(cand):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            out.append((i, j))
    return sorted(out)


def beats_of_the_score(truth, metre, notes, tol=0.3):
    """The printed beats and bar lines on the recording's clock: what tapping along gives.

    Each transcribed note that is a note of the score says when its printed moment sounds
    (the transcription's own time is used, as a person taps to what is heard; the time the
    score was stretched to is off by a few hundredths of a second, which at a fast tempo is
    a quarter of a sixteenth). The moments are evened out over the six printed positions on
    either side that lie within a quarter note, so that one late note does not move a beat;
    in slow music with a note or two to the beat that leaves each beat where its own note
    sounds, as a tap would be (evening out over the nearest positions however far apart put
    the beats of a freely played Gymnopédie a tenth of a second from its notes, and the page
    came out in thirty-seconds). Where the player repeats or skips (the printed position
    jumps while the recording runs on), each stretch is done on its own."""
    pts = sorted((notes[j].start, truth[i]["q"]) for i, j in pair(truth, notes, tol))
    runs, cur = [], [pts[0]]
    for a, b in zip(pts, pts[1:]):
        if b[1] < a[1] - 2.0 or b[1] - a[1] > 16.0 + 8.0 * (b[0] - a[0]):
            runs.append(cur)
            cur = []
        cur.append(b)
    runs.append(cur)
    beats, bars = [], []
    for run in runs:
        if len(run) < 8:
            continue
        qs = np.array(sorted({q for _, q in run}))
        ts = np.array([np.median([t for t, q in run if q == x]) for x in qs])
        near = [np.flatnonzero(np.abs(qs[max(0, i - 6) : i + 7] - qs[i]) <= 1.0) + max(0, i - 6) for i in range(len(qs))]
        ts = np.maximum.accumulate([np.polyval(np.polyfit(qs[w], ts[w], 1), qs[i]) if len(w) > 2 else ts[i] for i, w in enumerate(near)])
        lines = metre.bar_starts(qs[0] - 8.0, qs[-1] + 8.0)
        for a in lines:
            _, bar, beat, _, _ = metre.place(a + 1e-3)
            for k in range(int(round(bar / beat))):
                x = a + k * beat
                if qs[0] - 1e-6 <= x <= qs[-1] + 1e-6:
                    t = float(np.interp(x, qs, ts))
                    if beats and t - beats[-1] < 0.08:
                        continue
                    beats.append(t)
                    if k == 0:
                        bars.append(t)
    return np.array(beats), np.array(bars)


def bar_lines(plan, beats, bars):
    """How the written bars sit against the printed ones (both on the recording's clock).

    A page whose bars are the printed bars cut in half is easy to read and one whose bar lines
    fall anywhere is not, yet both put few notes in the printed place in the bar. So: how
    many printed bar lines have a written bar line on them, how many written bar lines are on
    a printed one, and how many printed beats and bars go into a written one (0.5: the
    written one is half as long). A line counts as on another within a quarter of a printed
    beat."""
    idx = plan["origin"] + np.array(plan["bar_lines"])
    marks = np.asarray(plan["beats"], float)
    written = np.interp(idx[(idx >= 0) & (idx < len(marks))], np.arange(len(marks)), marks)
    tol = 0.25 * float(np.median(np.diff(beats)))

    def on(a, b):
        b = np.sort(b)
        i = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
        return float(np.mean(np.minimum(np.abs(a - b[i - 1]), np.abs(a - b[i])) <= tol))

    def inside(longer, shorter):
        counts = [int(np.sum((shorter >= a - 1e-3) & (shorter < b - 1e-3))) for a, b in zip(longer, longer[1:])]
        return float(np.median([c for c in counts if c] or [0]))

    def per(w, p):
        n = inside(w, p)
        if n > 1:
            return n
        m = inside(p, w)
        return round(1.0 / m, 3) if m > 1 else n

    if len(written) < 3 or len(bars) < 3:
        return {}
    return {
        "printed_bar_lines_with_a_written_bar_line": round(on(bars, written), 3),
        "written_bar_lines_on_a_printed_bar_line": round(on(written, bars), 3),
        "printed_beats_in_a_written_beat": per(marks, beats),
        "printed_bars_in_a_written_bar": per(written, bars),
    }


def written_rows(plan):
    """One row per note on the page: its recording time and how it is written."""
    rows, per_beat = [], plan["quarters_per_beat"]
    lines = np.array(plan["bar_lines"], float) * per_beat  # bar lines in quarter notes
    for name, _, events in plan["parts"]:
        for start, length, members in events:
            q = start / plan["grid"] * per_beat
            k = min(max(int(np.searchsorted(lines, q + 1e-6, side="right")) - 1, 0), len(lines) - 2)
            for n in members:
                rows.append(dict(note=n, part=name, q=q, pos=q - lines[k], bar=lines[k + 1] - lines[k], value=length / plan["grid"] * per_beat))
    return rows


def compare(truth, plan, tol):
    written = written_rows(plan)
    pairs = pair(truth, [w["note"] for w in written], tol)
    if len(pairs) < 20:
        return {"written_notes_that_are_in_the_score": len(pairs)}
    by_part = {}
    for t, w in pairs:
        by_part.setdefault(truth[t]["part"], []).append((truth[t], written[w]))

    def spacing(f, part=None):
        ok = n = 0
        for name, seq in by_part.items():
            if part and name != part:
                continue
            for (t0, w0), (t1, w1) in zip(seq, seq[1:]):
                gap = t1["q"] - t0["q"]
                if 0.0 < gap <= 2.0 * t0["bar"]:
                    n += 1
                    ok += abs((w1["q"] - w0["q"]) * f - gap) < NEAR
        return ok / max(n, 1)

    f = max(FACTORS, key=lambda x: (round(spacing(x), 3), -abs(np.log(x))))

    def circular(a, b, period):
        d = (a - b) % period
        return min(d, period - d)

    def measures(seq, part=None):
        n = max(len(seq), 1)
        value = [w["value"] * f - t["value"] for t, w in seq]
        return {
            "notes": len(seq),
            "spacing_as_printed": round(spacing(f, part), 3),
            "right_place_in_the_beat": round(sum(circular(w["pos"] * f, t["pos"], t["beat"]) < NEAR for t, w in seq) / n, 3),
            "right_place_in_the_bar": round(sum(abs(w["pos"] * f - t["pos"]) < NEAR for t, w in seq) / n, 3),
            "note_value_as_printed": round(sum(abs(v) < NEAR for v in value) / n, 3),
            "written_longer_than_printed": round(sum(v >= NEAR for v in value) / n, 3),
            "written_shorter_than_printed": round(sum(v <= -NEAR for v in value) / n, 3),
        }

    everything = [x for seq in by_part.values() for x in seq]
    printed = Counter(t["sig"] for t, _ in everything)
    return {
        "written_time_signature": plan["signature"],
        "printed_time_signatures": dict(printed.most_common()),
        "written_values_times": round(f, 3),
        "written_bars": plan["bars"],
        "written_bars_in_another_time_signature": plan["report"]["bars_in_another_time_signature"]["bars"],
        "writer": {k: plan["report"][k] for k in ("tempo_bpm", "beat_divides_in", "cost_of_describing_the_note_starts_in_two_and_in_three", "pulse_sec", "marks_added", "pulses_between_first_beats") if k in plan["report"]},
        "bars_by_finest_note_value": plan["report"]["bars_by_finest_note_value"],
        "score_notes_on_the_page": round(len(pairs) / max(len(truth), 1), 3),
        "written_notes_that_are_in_the_score": round(len(pairs) / max(len(written), 1), 3),
        **measures(everything),
        "by_part": {name: measures(seq, name) for name, seq in by_part.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score")
    ap.add_argument("audio")
    ap.add_argument("model_notes")
    ap.add_argument("--beats", default=None, help="a beat tracker's marks (scripts/run_beats.py)")
    ap.add_argument("--strings", type=int, default=None)
    ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--transpose", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--movements", action="store_true", help="the recording holds several movements, one for each entry of the key's time signatures: judge each as a piece of its own")
    ap.add_argument("--keep-truth", default=None, help="a .json file to keep the score laid on the recording in, so that a second run need not line it up again")
    args = ap.parse_args()

    metre = score_metre.Metre(Path(args.score).with_name("metre.json"))
    if args.keep_truth and Path(args.keep_truth).exists():
        truth = json.loads(Path(args.keep_truth).read_text())
    else:
        parts, _, _, _, info = eval_ensemble.line_up(args.score, args.audio, args.transpose)
        placed = info.pop("placed")
        truth = truth_rows(parts, placed, metre, info.get("parts_moved_against_the_others", ()))
        if args.keep_truth:
            Path(args.keep_truth).write_text(json.dumps(truth))
    with_places(truth, metre)
    staves, decided = ensemble.staves(args.model_notes, args.audio, args.strings)
    report = {"score_notes_played": len(truth), "staves": decided["staves"]}
    found = json.loads(Path(args.beats).read_text()) if args.beats else None

    def judged(truth, staves, lo=-np.inf, hi=np.inf):
        """The two comparisons for the stretch of the recording from lo to hi seconds."""
        out = {}
        beats, bars = beats_of_the_score(truth, metre, [n for _, _, notes, _ in staves for n in notes], args.tol)
        out["printed_beats_laid_on_the_recording"] = {"beats": len(beats), "bars": len(bars)}
        plan = score.plan(staves, beats, bars, taps=True)
        out["as_tapped_from_the_printed_score"] = compare(truth, plan, args.tol)
        if found:
            marks, firsts = (np.array([x for x in found[k] if lo <= x < hi]) for k in ("beats", "downbeats"))
            plan = score.plan(staves, marks, firsts)
            out["beat_tracker"] = {**compare(truth, plan, args.tol), "bar_lines": bar_lines(plan, beats, bars)}
        return out

    if args.movements:  # each entry of the key's time signatures begins a movement, judged as a piece of its own
        starts = [s[0] for s in metre.signatures] + [np.inf]
        groups = [[r for r in truth if a <= r["q"] < b] for a, b in zip(starts, starts[1:])]
        cuts = [-np.inf] + [0.5 * (max(r["end"] for r in g) + min(r["start"] for r in h)) for g, h in zip(groups, groups[1:])] + [np.inf]
        report["movements"] = {}
        for k, g in enumerate(groups):
            lo, hi = cuts[k], cuts[k + 1]
            inside = [(name, clef, [n for n in notes if lo <= n.start < hi], one) for name, clef, notes, one in staves]
            report["movements"]["%d (%s)" % (k + 1, metre.signatures[k][3])] = {"from_sec": None if k == 0 else round(lo, 1), "score_notes_played": len(g), **judged(g, inside, lo, hi)}
    else:
        both = judged(truth, staves)
        report["printed_beats_laid_on_the_recording"] = both.pop("printed_beats_laid_on_the_recording")
        report["beats"] = both
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
