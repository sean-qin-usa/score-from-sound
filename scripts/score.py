"""Write transcribed parts as a score meant to be read and played, not only checked.

What separates a playable score from a list of notes is decided here, each by a stated rule:

  beats and bars   from a person's taps (scripts/tap_along.html), used as tapped, every bar
                   tap a bar line; or from a beat tracker's marks (scripts/run_beats.py), made
                   into a steady pulse, grouped into beats and bars (steady_pulse, metre) with
                   bar lines that follow the tracker's first-beats (follow_bars); else from the
                   plain beat finder with four beats to the bar
  how beats divide in two or in three, and which note values each bar needs: the grid under
                   which the bar's note starts are least surprising (grids_by_bar). A piece
                   whose beat divides in three is written in 6/8, 9/8 or 12/8 with the beat as
                   a dotted quarter; a bar of triplets in a piece that divides in two is
                   written as triplets
  one line         in a part for one melodic instrument a note ends where the next begins;
                   two notes are a double stop only if they start together
  rests            a gap shorter than half a beat is not a rest: the note is held through it.
                   (Four other rules, by seconds and by the share of the time to the next
                   note, wrote 68% of note values as printed, as this one does.)
  key signatures   chosen per section (amt.key_by_section) and every note spelled in its key; a
                   change must save four seconds of out-of-key music. On six pieces with known
                   keys that found every main key, a set of variations' minor variation and
                   all three stretches in a remote key in a song arrangement (at six seconds:
                   one of the three), and it also marks tonal areas inside sonata movements
                   that an editor would leave to accidentals
  the keyboard     divided between the hands by duet.split_hands, one layer per hand

scripts/eval_rhythm.py checks the result against printed scores. With the beats right, 80%
of notes stand where the print has them (96 to 99% on four movements, 60 to 80% in fast or
free ones); with a tracker's beats the spacing of the notes is as good and the bar lines are
the weak part. The clean score has no marks; the marked copy colours the notes the checks doubt.

usage (as a module): score.write(path, parts, beats, downbeats, ...); score.plan(...) returns the
same decisions without engraving them
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amt  # noqa: E402


def steady_pulse(beats):
    """Turn a beat tracker's marks into an even pulse.

    A tracker that reports each beat it is sure of, without requiring them to be evenly
    spaced, leaves beats out where the music is quiet or free and now and then marks every
    second or third pulse. The gaps between its marks are then whole multiples of one pulse.
    That pulse is the longest period of which nearly all gaps are a multiple (within 15%);
    it is followed through the piece as the tempo drifts (a running median over nine gaps),
    and every gap of two or more pulses is filled in evenly. A mark closer than 60% of a pulse
    to the one before is dropped. Returns (pulse times, the pulse period found, marks added,
    which pulses were the tracker's own marks)."""
    beats = np.asarray(beats, float)
    gaps = np.diff(beats)
    periods = np.geomspace(0.18, 1.6, 120)

    def fits(period):
        m = gaps / period
        return np.mean((np.abs(m - np.round(m)) < 0.15) & (np.round(m) >= 1))

    score = np.array([fits(q) for q in periods])
    period = float(periods[np.flatnonzero(score >= 0.9 * score.max())[-1]])
    keep = [0]
    for i in range(1, len(beats)):
        if beats[i] - beats[keep[-1]] >= 0.6 * period:
            keep.append(i)
    beats = beats[keep]
    gaps = np.diff(beats)
    local = np.full(len(gaps), period)
    for _ in range(2):
        counts = np.maximum(np.round(gaps / local), 1)
        unit = gaps / counts
        local = np.array([np.median(unit[max(0, i - 4) : i + 5]) for i in range(len(gaps))])
    counts = np.maximum(np.round(gaps / local), 1).astype(int)
    out = []
    for b, g, c in zip(beats[:-1], gaps, counts):
        out += [b + g * k / c for k in range(c)]
    out.append(beats[-1])
    return np.array(out), period, int(counts.sum() - len(counts)), np.r_[0, np.cumsum(counts)]


def follow_bars(n_beats, first_beats, per_bar, change_cost=4.0, accent=None, accent_cost=0.5):
    """Bar lines that follow a tracker's first-beats-of-the-bar through the piece.

    Counting `per_bar` beats from one starting point fails as soon as the pulse gains or
    loses a single beat: every bar line after it is wrong (on one sonata movement the bars
    slipped by one beat five times, and a quarter of the notes stood on the right beat of the
    bar). So the bars may shift: at every beat the bar lines are in one of `per_bar` positions,
    a first-beat mark that is not on a bar line costs 1, and moving the bar lines costs
    `change_cost`, so they move only when four marks in a row say so. Where they move there is
    one bar of another length.

    A tracker that marks every second beat of a bar of four says nothing about which of the
    two begins the bar. `accent` (0 to 1 for each beat, see `accents`) settles that: an
    accented beat that is not on a bar line costs up to `accent_cost`, half of what a
    first-beat mark costs, so the marks decide wherever they have a say.
    Returns the indices of the beats that begin a bar."""
    marked = np.zeros(n_beats, bool)
    marked[np.asarray(first_beats, int)] = True
    weight = np.zeros(n_beats) if accent is None else accent_cost * np.asarray(accent, float)
    cost = np.zeros((n_beats, per_bar))
    back = np.zeros((n_beats, per_bar), int)
    for i in range(n_beats):
        here = np.array([(float(marked[i]) + weight[i]) * (i % per_bar != ph) for ph in range(per_bar)])
        if i == 0:
            cost[i] = here
            continue
        prev = cost[i - 1]
        k = int(np.argmin(prev))
        back[i] = np.where(prev <= prev[k] + change_cost, np.arange(per_bar), k)
        cost[i] = here + np.minimum(prev, prev[k] + change_cost)
    phase = np.zeros(n_beats, int)
    phase[-1] = int(np.argmin(cost[-1]))
    for i in range(n_beats - 1, 0, -1):
        phase[i - 1] = back[i][phase[i]]
    return np.flatnonzero(np.arange(n_beats) % per_bar == phase)


LAGS = (2, 3, 4, 6, 8, 9, 12)
CLEARLY = 0.03  # how much more alike the beats must be at one spacing than at another to say so


def pattern_repeats(notes, beats, slots=12):
    """How alike the note starts of one beat are to those of the beat 2, 3, 4, 6, 8, 9 and 12
    beats later (a correlation, 1 for identical).

    Music repeats its rhythm bar by bar and, inside the bar, beat group by beat group: a
    siciliano's long-short-long comes back every three eighths, an Alberti bass every two or
    four. Each beat is described by where in it notes start (twelve slots, so that halves,
    thirds and quarters of a beat all have their own) and how long those notes are (a long
    note counts for more, up to two beats). Returns {lag: correlation}."""
    x = np.asarray(amt.to_beats(np.array([n.start for n in notes]), beats))
    y = np.asarray(amt.to_beats(np.array([n.end for n in notes]), beats))
    k = np.floor(x * slots + 0.5).astype(int)
    ok = (k >= 0) & (k < (len(beats) - 1) * slots)
    f = np.zeros(max(len(beats) - 1, 1) * slots)
    np.add.at(f, k[ok], np.minimum(y - x, 2.0)[ok] + 0.25)
    f = f.reshape(-1, slots)
    f = f - f.mean(axis=0)
    out = {}
    for lag in LAGS:
        a, b = f[:-lag], f[lag:]
        out[lag] = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9)) if len(f) > 2 * lag else 0.0
    return out


def accents(notes, beats, longest):
    """How much each beat sounds like the first of a bar, 0 to 1, from three things a bar's
    first beat tends to have: the longest note that starts on it (as a share of `longest`
    beats), the lowest (how far below the piece's middle, up to two octaves), and new harmony
    (pitch classes that start in the beat and were not played in the beat before, up to
    four). The three are averaged."""
    x = np.asarray(amt.to_beats(np.array([n.start for n in notes]), beats))
    y = np.asarray(amt.to_beats(np.array([n.end for n in notes]), beats))
    pitch = np.array([n.pitch for n in notes])
    k = np.round(x).astype(int)
    on = (np.abs(x - k) < 0.17) & (k >= 0) & (k < len(beats))
    long = np.zeros(len(beats))
    np.maximum.at(long, k[on], np.minimum(y - x, longest)[on] / longest)
    low = np.zeros(len(beats))
    np.maximum.at(low, k[on], np.clip(np.median(pitch) - pitch[on], 0.0, 24.0) / 24.0)
    inside = np.floor(x + 0.17).astype(int)
    classes = [set() for _ in beats]
    for b, q in zip(inside, pitch):
        if 0 <= b < len(beats):
            classes[b].add(int(q) % 12)
    fresh = np.array([min(len(classes[i] - classes[i - 1]), 4) / 4.0 if i else 0.0 for i in range(len(beats))])
    return (long + low + fresh) / 3.0


def clear_start(bars, firsts, accent, step, clearly=0.15):
    """Whether the bars found begin where bars begin, or could as well begin `step` beats
    (or a multiple of it) later. They are clear when twice as many of the tracker's
    first-beats fall on them as on any other placing, or when the beats they start on are
    accented at least 15% more than those of any other placing and the tracker does not say
    otherwise."""
    bars = np.asarray(bars, int)
    usual = int(np.bincount(np.diff(bars)).argmax()) if len(bars) > 1 else step
    marked = np.zeros(len(accent), bool)
    marked[np.asarray(firsts, int)] = True
    others = [np.clip(bars + s, 0, len(accent) - 1) for s in range(step, usual, step)]
    if not others:
        return True
    on, off = int(marked[bars].sum()), max(int(marked[o].sum()) for o in others)
    here, there = float(accent[bars].mean()), max(float(accent[o].mean()) for o in others)
    return (on >= 8 and on >= 2 * off) or (here > 0 and here - there >= clearly * here and on >= 0.8 * off)


def metre(marks, downbeats, notes=None):
    """Beats, beats per bar and where bars start, from a tracker's marks and its first-beats.

    The marks are first made into a steady pulse. If the tracker itself mostly marked every
    second or third of those pulses, that spacing is the beat and the pulse was its
    subdivision.

    How the beats group is then read from the notes where there are notes to read
    (`pattern_repeats`): in threes when the rhythm comes back more alike three (or nine)
    beats later than two or four beats later, else in twos. A tracker's first-beats were the
    only evidence before, and on slow music in three they come every second beat as often
    as every third. Without notes the first-beats decide as before: mostly twos and fours,
    or mostly threes and sixes.

    In threes, three pulses make one beat that divides in three (6/8, 9/8, 12/8) when such a
    beat lasts between 0.4 and 1.3 seconds, two, three or four of them to the bar, whichever
    spacing the rhythm repeats at best (four only if clearly better than two). When the
    pulse is slower than that, the bar is three pulses (3/4) unless the rhythm repeats
    clearly better every six or nine pulses, which is a slow 6/8 or 9/8 with the pulse as
    its eighth. In twos, a pulse faster than 0.4 seconds is half a beat, and there are four
    beats to the bar when the tracker's first-beats are four apart at least half as often
    as two apart, or when the rhythm repeats clearly better every four beats than every
    two. The bar lines then follow the first-beats (follow_bars), and where those leave it
    open, the beats that sound like the first of a bar (accents). A bar longer than the
    grouping needs (four beats and not two, two or three beats of three and not one) is
    kept only where it is clear which beat begins it (clear_start).
    Returns a dict: beats (times), per_bar, bar_starts (indices of the beats that begin a
    bar), division (3 when the beat is known to divide in three, else None), and what was found."""
    pulse, period, added, own = steady_pulse(marks)
    spacing = np.diff(own)
    usual = int(np.bincount(spacing).argmax()) if len(spacing) else 1
    if usual > 1:  # the tracker's own beat is every `usual`-th pulse
        first = int(np.bincount(own % usual, minlength=usual).argmax())
        pulse, period = pulse[first::usual], period * usual
    idx = np.unique([int(np.argmin(np.abs(pulse - d))) for d in downbeats]) if downbeats is not None and len(downbeats) >= 4 else np.array([], int)
    gaps = np.diff(idx)
    count = lambda n: int(np.sum(gaps == n))
    threes = count(3) + count(6) + count(9) + count(12)
    twos = count(2) + count(4) + count(8)
    rep = pattern_repeats(notes, pulse) if notes is not None and len(notes) >= 40 and len(pulse) > 30 else None
    in_three = max(rep[3], rep[9]) > max(rep[2], rep[4]) if rep else bool(len(idx)) and threes > twos
    if in_three:
        compound = 0.4 <= 3 * period <= 1.3
        if rep:
            if compound:
                per_bar = 3 if rep[9] > max(rep[6], rep[12]) else 4 if rep[12] > rep[6] + CLEARLY else 2
            else:
                per_bar = 3 if rep[9] > max(rep[3], rep[6]) + CLEARLY else 2 if rep[6] > rep[3] + CLEARLY else 1
                compound = per_bar > 1
        else:
            per_bar = max((n for n in (2, 3, 4) if count(3 * n) >= 0.5 * max(count(6), count(9), count(12), 1)), default=2)
        if compound:
            k, division = 3, 3
        else:
            k, division, per_bar = 1, None, 3
    else:
        k, division = (2, None) if period < 0.4 else (1, None)
        four = count(4 * k) >= 0.5 * count(2 * k) if len(idx) else True
        if rep and not four:
            four = rep[4 * k] > rep[2 * k] + CLEARLY
        per_bar = 4 if four else 2
    start = int(np.bincount(idx % k, minlength=k).argmax()) if len(idx) else 0
    beats = pulse[start::k]
    firsts = np.unique([int(np.argmin(np.abs(beats - d))) for d in downbeats]) if len(idx) else np.array([], int)
    if not len(firsts):
        bars = np.arange(0, len(beats), per_bar)
    elif not rep:
        bars = follow_bars(len(beats), firsts, per_bar)
    else:
        # the shortest bar the grouping allows: one beat of three, three beats, or two beats.
        # A longer bar that begins on the wrong beat puts every note in the wrong place, and a
        # bar cut in half only reads as a different time signature, so the longer bar is
        # written only where it is clear which beat it begins on (clear_start)
        unit = 1 if division == 3 else 3 if in_three else 2
        accent = accents(notes, beats, per_bar)
        bars = follow_bars(len(beats), firsts, per_bar, accent=accent)
        if per_bar > unit and not clear_start(bars, firsts, accent, unit):
            per_bar = unit
            bars = follow_bars(len(beats), firsts, per_bar, accent=accents(notes, beats, per_bar))
    found = {"beats": beats, "per_bar": per_bar, "phase": int(bars[0]) % per_bar, "bar_starts": bars, "division": division, "pulse_sec": round(period, 3), "marks_added": added, "tracker_marked_every": usual, "pulses_between_first_beats": {int(n): count(n) for n in sorted(set(gaps.tolist()))}}
    if rep:
        found["rhythm_repeats_after_pulses"] = {int(n): round(v, 2) for n, v in rep.items()}
    return found


def from_taps(taps, bar_taps):
    """Beats and bars from a person tapping along (scripts/tap_along.html).

    A person's taps are complete and in the right metre, which no tracker here manages on
    freely played music. They are used as tapped. Moving each tap onto the nearest note start,
    and first taking out the lag all taps share, was tried on simulated taps (the true beats,
    30 ms early on average and scattered by 40 ms) and did not bring them closer to the true
    beat on any of three pieces (33 to 34 ms, 39 to 35, 37 to 43): in busy music the nearest
    note is often not the one on the beat. A tap error of that size is well inside an eighth
    note, so the note values come out the same.

    Every bar tap is a bar line, so a bar has as many beats as were tapped in it: a change of
    time signature, an upbeat or a bar stretched by a pause is written as it was tapped, and
    nothing after it shifts. Counting a fixed number of beats from the first bar tap put a
    third of the notes of a movement with repeats on the wrong beat of the bar, since one odd
    bar moves every later bar line. Without bar taps: four beats to the bar from the first tap."""
    beats = np.array(sorted(taps), float)
    beats = beats[np.r_[True, np.diff(beats) > 0.05]]
    is_bar = np.array([bool(len(bar_taps)) and float(np.min(np.abs(np.asarray(bar_taps, float) - t))) < 2e-3 for t in beats])
    idx = np.flatnonzero(is_bar)
    gaps = np.diff(idx)
    per_bar = int(np.bincount(gaps).argmax()) if len(gaps) else 4
    if not len(idx):
        idx = np.arange(0, len(beats), per_bar)
    return {"beats": beats, "per_bar": per_bar, "phase": int(idx[0]) % per_bar, "bar_starts": idx, "division": None, "taps": int(len(beats))}


SCATTER = (0.015, 0.02, 0.03, 0.045, 0.065)  # seconds: how tightly notes are played to their place, tried in turn
TRIPLET = 3.0  # what a bar in triplets must gain over the best plain grid: triplets are the exception
FASTEST = 0.06  # seconds: no grid step is shorter than the fastest notes anyone plays, about sixteen a second
UNIT = 48  # every position is counted in 48ths of a beat, which all the grids below divide
SIMPLE = (1, 2, 4, 8, 16, 3, 6)  # steps per beat when the beat divides in two: plain values, and triplets
COMPOUND = (3, 6, 12, 24)  # when it divides in three


def grids_by_bar(pos, lines, beat_sec, change_cost=6.0, division=None, sigma=0.03, stray=0.1):
    """Which grid each bar is written on, and whether the beat divides in two or in three.

    One grid for a whole piece fails wherever the tempo or the figuration changes: sixteenths
    of a slow beat are too coarse for an Adagio's thirty-seconds, and a variation in triplets
    has no place on a grid of sixteenths. So each bar takes the grid under which its note
    starts are least surprising. A note is taken to sit on one of the grid's points, any of
    them equally likely, and to be played within `sigma` seconds of it (the scatter of played
    notes about their printed place: 12 to 25 ms on piano recordings, 42 ms on a slow string
    quartet); or, one time in `stray`, to be no part of the rhythm at all (a wrong note of
    the transcription, an ornament) and to fall anywhere. On a finer grid every note has more
    places it could have been, which counts against it, so a finer grid wins only where
    enough notes need it: about one in five at a slow tempo, and more and more as the grid
    step nears the scatter, where "between two grid points" stops meaning anything and stray
    notes would otherwise look like fast ones. A bar changes grid only when that makes the
    notes less surprising by more than `change_cost`, so one odd bar does not.

    The beat divides in three when the bars' best three-way grids make the piece less
    surprising than their best two-way grids; triplets inside a two-way piece are then a
    matter of single bars. pos: note starts in beats from the first bar line; lines: the bar
    lines in beats; beat_sec: seconds per beat in each bar.
    Returns (2 or 3, [steps per beat of each bar], surprise in two, surprise in three)."""
    pos = np.asarray(pos, float)
    n_bars = len(lines) - 1
    bar = np.clip(np.searchsorted(lines, pos, side="right") - 1, 0, n_bars - 1)
    sec = np.asarray(beat_sec, float)[bar]
    grids = sorted(set(SIMPLE + COMPOUND))
    cost = np.zeros((n_bars, len(grids)))
    triplet_cols = []
    for j, g in enumerate(grids):
        f = (pos * g) % 1.0
        d = np.minimum(f, 1.0 - f) / g * sec  # seconds from the nearest grid point
        on_grid = (1.0 - stray) / g * np.exp(-0.5 * (d / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
        np.add.at(cost[:, j], bar, -np.log(on_grid + stray / sec))
        if g > 3:
            cost[np.asarray(beat_sec, float)[:n_bars] / g < FASTEST, j] = np.inf
        if g in (3, 6):
            triplet_cols.append(j)
    two = float(cost[:, [grids.index(g) for g in SIMPLE if g not in COMPOUND]].min(axis=1).sum())
    three = float(cost[:, [grids.index(g) for g in COMPOUND]].min(axis=1).sum())
    if division is None:
        division = 3 if three < two else 2
    allowed = [grids.index(g) for g in (COMPOUND if division == 3 else SIMPLE)]
    if division == 2:
        cost[:, triplet_cols] += TRIPLET
    c = cost[:, allowed]
    best = np.zeros_like(c)
    back = np.zeros(c.shape, int)
    best[0] = c[0]
    for b in range(1, n_bars):
        stay = best[b - 1]
        k = int(np.argmin(stay))
        move = stay[k] + change_cost
        back[b] = np.where(stay <= move, np.arange(len(allowed)), k)
        best[b] = c[b] + np.minimum(stay, move)
    path = [int(np.argmin(best[-1]))]
    for b in range(n_bars - 1, 0, -1):
        path.append(int(back[b][path[-1]]))
    return division, [grids[allowed[k]] for k in path[::-1]], round(two, 1), round(three, 1), float(best[-1].min())


def lay_out(notes, beats, origin, lines, grids, one_line):
    """Notes -> [(start, length, [notes])] in 48ths of a beat from the first bar line, each
    start and end moved onto the grid of its own bar, then cleaned for reading."""
    lines = np.asarray(lines, float)

    def snap(t):
        x = float(amt.to_beats(t, beats)) - origin
        g = grids[int(np.clip(np.searchsorted(lines, x, side="right") - 1, 0, len(grids) - 1))]
        return int(round(x * g)) * (UNIT // g), UNIT // g

    groups = {}
    for n in notes:
        s, step = snap(n.start)
        e = max(snap(n.end)[0], s + step)
        groups.setdefault(s, []).append((e, n))
    starts = sorted(groups)
    out = []
    for i, s in enumerate(starts):
        members = groups[s]
        if one_line and len(members) > 2:  # a string player's double stop has two notes: keep the two longest
            members = sorted(members, key=lambda m: -m[0])[:2]
        end = max(e for e, _ in members)
        nxt = starts[i + 1] if i + 1 < len(starts) else None
        if nxt is not None:
            if end > nxt or nxt - end < UNIT // 2:  # legato, or a gap too short to be a rest
                end = nxt
        seen = {}
        for _, n in members:
            seen.setdefault(n.pitch, n)
        out.append((s, end - s, list(seen.values())))
    return out


def pieces(a, b, grid, bar_lines):
    """Split the span [a, b), counted in grid steps, the way it is written: at every bar line
    (`bar_lines`, in grid steps, ascending), and at every beat it crosses unless it starts on a
    beat and lasts whole beats. A note that starts between beats and runs into the next beat
    is shown as two tied notes, and rests never hide where the beats are. Returns [(start, length)]."""
    out = []
    while a < b:
        k = int(np.searchsorted(bar_lines, a, side="right"))
        stop = min(b, int(bar_lines[k])) if k < len(bar_lines) else b
        if a % grid == 0 and stop - a >= grid:
            take = (stop - a) // grid * grid
        else:
            take = min(stop, (a // grid + 1) * grid) - a
        out.append((a, take))
        a += take
    return out


def note_values(length):
    """A length in quarter notes as note values that exist (longest first), to be tied."""
    out = []
    for v in (6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.375, 0.25, 0.1875, 0.125, 0.0625):
        while length >= v - 1e-9:
            out.append(v)
            length -= v
    return out


def values_within(a, n, division):
    """The note values for a span of `n` 48ths of a beat that starts `a` 48ths into the piece
    (a whole number of beats, or a span inside one beat), as quarter lengths to be tied.

    When the beat divides in two, a span that begins and ends on plain subdivisions of the
    beat is written in plain values; any other is a triplet figure and is written in triplet
    values (a triplet quarter, eighth or sixteenth), each starting where one can."""
    from fractions import Fraction

    if division == 3:
        return note_values(n / UNIT * 1.5)
    if a % 3 == 0 and n % 3 == 0:
        return note_values(n / UNIT)
    out, at = [], a % UNIT
    while n > 0:
        v = next((v for v in (32, 16, 8) if v <= n and at % min(v, 16) == 0), None)
        if v is None:  # not on the triplet grid either: leave the engraver to make what it can of it
            out.append(Fraction(n, UNIT))
            break
        out.append(Fraction(v, UNIT))
        at, n = at + v, n - v
    return out


def plan(parts, beats, downbeats=None, key_change_sec=4.0, taps=False, **grid_options):
    """Every decision about how the notes are written, before anything is engraved.

    parts: [(name, clef, notes, one_line)] with notes in the recording's seconds. `beats`
    with `downbeats` are a beat tracker's marks (made steady and grouped by `metre`), or with
    `taps` a person's taps (`from_taps`); `beats` alone are taken as they are, four to the bar.
    Returns a dict: the commonest time signature and the one of every bar, the bar lines
    (in beats from the first), how the beat divides, the grid of every bar (steps per beat),
    quarter notes per beat, the key of every bar, and for each part its events [(start,
    length, notes)] counted in 48ths of a beat from the first bar line. scripts/eval_rhythm.py
    checks these against a printed score."""
    if taps:
        found = from_taps(beats, [] if downbeats is None else downbeats)
    elif downbeats is not None:
        found = metre(np.asarray(beats, float), np.asarray(downbeats, float), [n for _, _, notes, _ in parts for n in notes])
    else:
        found = {"beats": np.asarray(beats, float), "per_bar": 4, "phase": 0, "division": None}
    beats, per_bar, phase = found["beats"], found["per_bar"], found["phase"]
    everything = [n for _, _, notes, _ in parts for n in notes]
    # bar lines, counted in beats: where the taps put them, else every `per_bar` beats from
    # beat `phase`; whole bars are added before and after until every note is inside one
    earliest = min(float(amt.to_beats(n.start, beats)) for n in everything)
    latest = max(float(amt.to_beats(n.end, beats)) for n in everything)
    lines = [int(x) for x in found["bar_starts"]] if "bar_starts" in found else [phase]
    while lines[0] > earliest:
        lines.insert(0, lines[0] - per_bar)
    while lines[-1] <= latest + per_bar:
        lines.append(lines[-1] + per_bar)
    origin = lines[0]
    lines = [x - origin for x in lines]
    n_bars = len(lines) - 1
    step = float(np.median(np.diff(beats)))
    bar_times = [float(np.interp(origin + x, np.arange(len(beats)), beats, left=beats[0] + (origin + x) * step, right=beats[-1] + (origin + x - len(beats) + 1) * step)) for x in lines[:-1]]
    bar_sec = float(np.median(np.diff(bar_times))) if n_bars > 1 else 2.0
    keys = amt.key_by_section(everything, bar_times, change_cost=key_change_sec / bar_sec)
    bpm = 60.0 / step
    # how the beat divides, and the grid of every bar, from how the note starts fit (grids_by_bar)
    # a note only one of two note sources wrote keeps that source's own timing (and is more
    # often wrong), so where a cross-check was run only the notes both wrote say what the grid is
    voters = [n for n in everything if n.seen >= 1.0]
    if len(voters) < 0.3 * len(everything):
        voters = everything
    starts = np.asarray(amt.to_beats(np.array([n.start for n in voters]), beats)) - origin
    beat_sec = np.diff(np.r_[bar_times, bar_times[-1] + bar_sec]) / np.maximum(np.diff(lines), 1)
    sigmas = grid_options.pop("sigmas", SCATTER)
    tried = {x: grids_by_bar(starts, lines, beat_sec, division=found["division"], sigma=x, **grid_options) for x in sigmas}
    sigma = min(tried, key=lambda x: tried[x][4])
    division, grids, fit_two, fit_three, _ = tried[sigma]
    ql = 1.5 if division == 3 else 1.0  # quarter lengths per beat
    signatures = ["%d/8" % (3 * n) if division == 3 else "%d/4" % n for n in np.diff(lines)]
    signature = max(set(signatures), key=signatures.count)
    laid = [(label, clef_name, lay_out(notes, beats, origin, lines, grids, one_line)) for label, clef_name, notes, one_line in parts]
    names = {1: "quarter", 2: "eighth", 4: "sixteenth", 8: "thirty-second", 16: "sixty-fourth", 3: "triplet eighth", 6: "triplet sixteenth"} if division == 2 else {3: "eighth", 6: "sixteenth", 12: "thirty-second", 24: "sixty-fourth"}
    finest = {names[g]: grids.count(g) for g in sorted(set(grids))}
    changes = [(b + 1, k) for b, k in enumerate(keys) if b == 0 or keys[b - 1] != k]
    odd = [(b + 1, x) for b, x in enumerate(signatures) if x != signature and (b == 0 or signatures[b - 1] != x)]
    report = {"time_signature": signature, "bars_in_another_time_signature": {"bars": sum(x != signature for x in signatures), "first_of_each_run": odd[:12]}, "beats_per_bar": per_bar, "beat_divides_in": division, "cost_of_describing_the_note_starts_in_two_and_in_three": [fit_two, fit_three], "timing_scatter_sec": sigma, "bars_by_finest_note_value": finest, "bars": n_bars, "tempo_bpm": round(bpm, 1), "key_signatures_from_bar": changes}
    report.update({k: found[k] for k in ("pulse_sec", "marks_added", "tracker_marked_every", "pulses_between_first_beats", "rhythm_repeats_after_pulses", "taps") if k in found})
    return {"signature": signature, "per_bar": per_bar, "division": division, "grid": UNIT, "grids": grids, "quarters_per_beat": ql, "bars": n_bars, "bar_lines": lines, "signatures": signatures, "keys": keys, "bpm": bpm, "beats": beats, "origin": origin, "parts": laid, "report": report}


def write(path, parts, beats, downbeats=None, key_change_sec=4.0, marks=False, title=None, taps=False):
    """Engrave what `plan` decided as MusicXML. Returns a dict describing the choices made."""
    from music21 import chord as m21chord
    from music21 import clef, instrument, key as m21key, metadata, meter, note as m21note, pitch as m21pitch, stream, tempo, tie as m21tie
    from music21.stream import makeNotation

    p = plan(parts, beats, downbeats, key_change_sec, taps)
    division, grid, ql, n_bars, keys, bpm = (p[k] for k in ("division", "grid", "quarters_per_beat", "bars", "keys", "bpm"))
    lines = np.array(p["bar_lines"]) * grid  # bar lines in grid steps
    whole_bars = {int(a): int(b - a) for a, b in zip(lines, lines[1:])}

    score = stream.Score()
    score.insert(0, metadata.Metadata())
    if title:
        score.metadata.title = title
    score.metadata.composer = "transcribed from a recording"
    for label, clef_name, events in p["parts"]:
        part = stream.Part()
        inst = instrument.Instrument()
        inst.partName = label
        part.insert(0, inst)
        part.insert(0, {"treble": clef.TrebleClef(), "alto": clef.AltoClef(), "bass": clef.BassClef()}[clef_name])
        for b, x in enumerate(p["signatures"]):
            if b == 0 or p["signatures"][b - 1] != x:
                part.insert(p["bar_lines"][b] * ql, meter.TimeSignature(x))
        part.insert(0, tempo.MetronomeMark(number=round(bpm), referent=1.5 if division == 3 else 1.0))
        for b, k in enumerate(keys):
            if b == 0 or keys[b - 1] != k:
                part.insert(p["bar_lines"][b] * ql, m21key.KeySignature(k))
        unit = ql / grid  # quarter lengths per grid step
        at = 0
        for start, length, members in events + [(int(lines[-1]), 0, None)]:
            spans = [(a, n, None) for a, n in pieces(at, start, grid, lines)]  # the silence before it
            if members:
                spans += [(a, n, members) for a, n in pieces(start, start + length, grid, lines)]
            sounding = [x for x in spans if x[2]]
            for a, n, who in spans:
                values = values_within(a, n, division)
                offset = a * unit
                for j, v in enumerate(values):
                    if who is None:
                        el = m21note.Rest()
                        if a in whole_bars and whole_bars[a] == n:
                            el.fullMeasure = True
                    else:
                        k = keys[min(max(int(np.searchsorted(lines, a, side="right")) - 1, 0), len(keys) - 1)]
                        names = [amt.spell(x.pitch, k) for x in sorted(who, key=lambda x: x.pitch)]
                        el = m21note.Note(m21pitch.Pitch(names[0])) if len(names) == 1 else m21chord.Chord([m21pitch.Pitch(x) for x in names])
                        first = (a, n) == sounding[0][:2] and j == 0
                        final = (a, n) == sounding[-1][:2] and j == len(values) - 1
                        if not (first and final):
                            el.tie = m21tie.Tie("start" if first else "stop" if final else "continue")
                        if marks and any(x.seen < 1.0 for x in who):
                            el.style.color = "#1f6fd0"  # only one of two note sources wrote this note
                        elif marks and any(x.conf < 0.5 for x in who):
                            el.style.color = "#d00000"  # the checks disagree about who plays it
                    el.quarterLength = v
                    part.insert(offset, el)
                    offset += v
            at = start + length
        measured = part.makeMeasures()
        # print an accidental only where the key signature and the bar so far do not already say it
        makeNotation.makeAccidentalsInMeasureStream(measured, overrideStatus=True)
        # beams and triplet brackets are made here, and the exporter is told to leave the
        # notation alone: left to itself it joins tied triplet notes into one note of a plain
        # value standing on a triplet's place, which no notation program can read
        try:
            measured.makeBeams(inPlace=True)
        except Exception:
            pass
        for m in measured.getElementsByClass(stream.Measure):
            makeNotation.makeTupletBrackets(m, inPlace=True)
        score.insert(0, measured)
    score.write("musicxml", fp=str(path), makeNotation=False)
    return p["report"]
