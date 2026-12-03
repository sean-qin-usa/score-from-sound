"""Write transcribed parts as a score meant to be read and played, not only checked.

What separates a playable score from a list of notes is decided here, each by a stated rule:

  beats and bars   from a beat tracker's marks (scripts/run_beats.py) when given, made into a
                   steady pulse and grouped into beats and bars (steady_pulse, metre); else
                   from the plain beat finder with four beats to the bar
  how beats divide in two or in three: whichever the notes' own starts say (more of them a
                   third of the way through a beat than half way means three, and the piece is
                   written in 6/8, 9/8 or 12/8 with the beat as a dotted quarter)
  one line         in a part for one melodic instrument a note ends where the next begins;
                   two notes are a double stop only if they start together
  rests            a gap shorter than half a beat is not a rest: the note is held through it
  note values      eighths, or sixteenths when a quarter of the note starts fall between eighths
  key signatures   chosen per section (amt.key_by_section) and every note spelled in its key; a
                   change must save four seconds of out-of-key music. On six pieces with known
                   keys that found every main key, a set of variations' minor variation and
                   all three stretches in a remote key in a song arrangement (at six seconds:
                   one of the three), and it also marks tonal areas inside sonata movements
                   that an editor would leave to accidentals
  the keyboard     divided between the hands by duet.split_hands, one layer per hand

Rhythm is the weakest of these: where the beat tracker loses the beat, bar lines and note
values are wrong even though the pitches are right. The clean score has no marks; the marked
copy colours the notes the checks doubt.

usage (as a module): score.write(path, parts, beats, downbeats, ...)
"""
import math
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
    to the one before is dropped. Returns (pulse times, the pulse period found, marks added)."""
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
    return np.array(out), period, int(counts.sum() - len(counts))


def metre(marks, downbeats):
    """Beats, beats per bar and where bars start, from a tracker's marks and its first-beats.

    The marks are first made into a steady pulse. The tracker's first-beats-of-the-bar then
    say how pulses group: the spacings between them, counted in pulses, are mostly twos and
    fours or mostly threes and sixes. Threes mean a beat of three pulses (6/8, 9/8, 12/8) when
    such a beat lasts between 0.4 and 1.3 seconds, else three beats to the bar; twos mean two
    or four beats to the bar, four when spacings of four are at least half as common as
    spacings of two. A pulse faster than 0.4 seconds in twos is taken as half a beat.
    Returns a dict: beats (times), per_bar, phase (index of a beat that starts a bar),
    division (3 when the beat is known to divide in three, else None), and what was found."""
    pulse, period, added = steady_pulse(marks)
    idx = np.unique([int(np.argmin(np.abs(pulse - d))) for d in downbeats]) if downbeats is not None and len(downbeats) >= 4 else np.array([], int)
    gaps = np.diff(idx)
    count = lambda n: int(np.sum(gaps == n))
    threes = count(3) + count(6) + count(9) + count(12)
    twos = count(2) + count(4) + count(8)
    if len(idx) and threes > twos:
        if 0.4 <= 3 * period <= 1.3:
            k, division = 3, 3
            per_bar = max((n for n in (2, 3, 4) if count(3 * n) >= 0.5 * max(count(6), count(9), count(12), 1)), default=2)
        else:
            k, division, per_bar = 1, None, 3
    else:
        k, division = (2, None) if period < 0.4 else (1, None)
        four = count(4 * k) >= 0.5 * count(2 * k) if len(idx) else True
        per_bar = 4 if four else 2
    span = k * per_bar
    start = int(np.bincount(idx % span, minlength=span).argmax()) if len(idx) else 0
    beats = pulse[start % k :: k]
    return {"beats": beats, "per_bar": per_bar, "phase": (start // k) % per_bar, "division": division, "pulse_sec": round(period, 3), "marks_added": added, "pulses_between_first_beats": {int(n): count(n) for n in sorted(set(gaps.tolist()))}}


def beat_division(onsets, beats):
    """2 if the beats divide in halves and quarters, 3 if in thirds, judged by the note starts."""
    frac = np.asarray(amt.to_beats(np.asarray(onsets), beats)) % 1.0
    thirds = np.sum((np.abs(frac - 1 / 3) < 0.06) | (np.abs(frac - 2 / 3) < 0.06))
    halves = np.sum(np.abs(frac - 0.5) < 0.06)
    return (3 if thirds > 1.5 * halves else 2), int(thirds), int(halves)


def lay_out(notes, beats, origin, grid, one_line):
    """Notes -> [(start, length, [notes])] on the grid (units: beats), cleaned for reading."""
    groups = {}
    for n in notes:
        s = round((float(amt.to_beats(n.start, beats)) - origin) * grid) / grid
        e = max(round((float(amt.to_beats(n.end, beats)) - origin) * grid) / grid, s + 1.0 / grid)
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
            if end > nxt or nxt - end < 0.5:  # legato, or a gap too short to be a rest
                end = nxt
        seen = {}
        for _, n in members:
            seen.setdefault(n.pitch, n)
        out.append((s, end - s, list(seen.values())))
    return out


def write(path, parts, beats, downbeats=None, key_change_sec=4.0, marks=False, title=None):
    """parts: [(name, clef, notes, one_line)] with notes in the recording's seconds. `beats`
    with `downbeats` are a beat tracker's marks (made steady and grouped by `metre`); `beats`
    alone are taken as they are, four to the bar. Returns a dict describing the choices made."""
    from music21 import chord as m21chord
    from music21 import clef, instrument, key as m21key, metadata, meter, note as m21note, pitch as m21pitch, stream, tempo
    from music21.stream import makeNotation

    if downbeats is not None:
        found = metre(np.asarray(beats, float), np.asarray(downbeats, float))
    else:
        found = {"beats": np.asarray(beats, float), "per_bar": 4, "phase": 0, "division": None}
    beats, per_bar, phase = found["beats"], found["per_bar"], found["phase"]
    everything = [n for _, _, notes, _ in parts for n in notes]
    division, thirds, halves = beat_division([n.start for n in everything], beats)
    division = found["division"] or division
    # the finest note value written is the finest the note starts call for: eighths, unless
    # at least a quarter of the starts lie nearer a sixteenth between two eighths than an eighth
    frac = (np.asarray(amt.to_beats(np.array([n.start for n in everything]), beats)) * division) % 1.0
    between = float(np.mean(np.abs(frac - 0.5) < 0.25))
    grid = division * (2 if between >= 0.25 else 1)
    ql = 1.5 if division == 3 else 1.0  # quarter lengths per beat
    signature = "%d/8" % (3 * per_bar) if division == 3 else "%d/4" % per_bar
    # the first full bar starts at beat `phase`; earlier notes get whole bars of their own
    earliest = min(float(amt.to_beats(n.start, beats)) for n in everything)
    origin = phase - per_bar * math.ceil(max(phase - earliest, 0.0) / per_bar)
    last = max(float(amt.to_beats(n.end, beats)) for n in everything) - origin
    n_bars = int(math.ceil(last / per_bar)) + 1
    bar_times = [float(np.interp(origin + b * per_bar, np.arange(len(beats)), beats, left=beats[0] + (origin + b * per_bar) * np.median(np.diff(beats)), right=beats[-1] + (origin + b * per_bar - len(beats) + 1) * np.median(np.diff(beats)))) for b in range(n_bars)]
    bar_sec = float(np.median(np.diff(bar_times))) if n_bars > 1 else 2.0
    keys = amt.key_by_section(everything, bar_times, change_cost=key_change_sec / bar_sec)
    bpm = 60.0 / float(np.median(np.diff(beats)))

    score = stream.Score()
    score.insert(0, metadata.Metadata())
    if title:
        score.metadata.title = title
    for label, clef_name, notes, one_line in parts:
        part = stream.Part()
        inst = instrument.Instrument()
        inst.partName = label
        part.insert(0, inst)
        part.insert(0, {"treble": clef.TrebleClef(), "bass": clef.BassClef()}[clef_name])
        part.insert(0, meter.TimeSignature(signature))
        part.insert(0, tempo.MetronomeMark(number=round(bpm), referent=1.5 if division == 3 else 1.0))
        for b, k in enumerate(keys):
            if b == 0 or keys[b - 1] != k:
                part.insert(b * per_bar * ql, m21key.KeySignature(k))
        for start, length, members in lay_out(notes, beats, origin, grid, one_line):
            k = keys[min(int(start // per_bar), len(keys) - 1)]
            names = [amt.spell(n.pitch, k) for n in sorted(members, key=lambda n: n.pitch)]
            el = m21note.Note(m21pitch.Pitch(names[0])) if len(names) == 1 else m21chord.Chord([m21pitch.Pitch(x) for x in names])
            el.quarterLength = length * ql
            if marks and any(n.seen < 1.0 for n in members):
                el.style.color = "#1f6fd0"  # only one of two note sources wrote this note
            elif marks and any(n.conf < 0.5 for n in members):
                el.style.color = "#d00000"  # the checks disagree about who plays it
            part.insert(start * ql, el)
        if part.highestTime < n_bars * per_bar * ql:  # every part runs to the last bar
            part.insert(n_bars * per_bar * ql - 1.0 / grid * ql, m21note.Rest(quarterLength=ql / grid))
        measured = part.makeMeasures().makeTies().makeRests(fillGaps=True, inPlace=False)
        # print an accidental only where the key signature and the bar so far do not already say it
        makeNotation.makeAccidentalsInMeasureStream(measured, overrideStatus=True)
        score.insert(0, measured)
    score.write("musicxml", fp=str(path))
    changes = [(b + 1, k) for b, k in enumerate(keys) if b == 0 or keys[b - 1] != k]
    out = {"time_signature": signature, "beats_per_bar": per_bar, "beat_divides_in": division, "note_starts_at_thirds_and_halves_of_a_beat": [thirds, halves], "finest_note_value": "sixteenth" if grid > division else "eighth", "share_of_starts_between_eighths": round(between, 2), "bars": n_bars, "tempo_bpm": round(bpm, 1), "key_signatures_from_bar": changes}
    out.update({k: found[k] for k in ("pulse_sec", "marks_added", "pulses_between_first_beats") if k in found})
    return out
