"""Check a two-violin transcription against sheet music (MusicXML, .mxl or MIDI).

The score is stretched onto the recording's timing (chroma alignment), then each written
note is looked for in the transcription.

usage: python -I scripts/eval_score.py <score> <audio> <out_dir> [--parts 0,1] [--tol 0.15]
--parts: which staves of the score are the two violins (0-based, default: first two)
"""
import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amt  # noqa: E402
import duet  # noqa: E402
import eval_urmp  # noqa: E402

HOP = 1024


def read_score(path):
    """Return [(part name, [(start, end, midi)])] in nominal seconds (tempo is irrelevant later)."""
    path = Path(path)
    parts = []
    if path.suffix.lower() in (".mid", ".midi"):
        import pretty_midi

        pm = pretty_midi.PrettyMIDI(str(path))
        for inst in pm.instruments:
            if not inst.is_drum:
                parts.append((inst.name or "part", sorted((n.start, n.end, n.pitch) for n in inst.notes)))
        return parts
    from music21 import converter

    sc = converter.parse(str(path))
    try:
        sc = sc.expandRepeats()
    except Exception:
        pass  # no repeats, or repeats music21 cannot unfold
    for p in sc.parts:
        notes = []
        for el in p.stripTies().flatten().notes:
            if getattr(el.duration, "isGrace", False) or el.quarterLength == 0:
                continue
            for pitch in el.pitches:
                notes.append((float(el.offset), float(el.offset + el.quarterLength), int(pitch.midi)))
        parts.append((p.partName or "part", sorted(notes)))
    return parts


def roll_chroma(notes, n_frames, sr=amt.SR):
    c = np.zeros((12, n_frames))
    for s, e, p in notes:
        a, b = int(s * sr / HOP), max(int(e * sr / HOP), int(s * sr / HOP) + 1)
        c[p % 12, a:b] += 1.0
        c[(p + 7) % 12, a:b] += 0.25  # third harmonic lands a fifth up
    return c


def align(score_notes, y, sr=amt.SR, onset_w=0.0, smooth=0, partial=False):
    """Map score time to recording time. Returns (warp function, mean alignment cost).

    onset_w  weight of a thirteenth feature marking where notes begin (score) and where the
             recording has attacks, so held chords and rests do not let the path drift
    smooth   median-filter the path over this many frames to remove jitter
    partial  the score covers only part of the recording: find where it fits instead of
             stretching it from the first second to the last
    The returned function has a .span attribute: the (start, end) seconds of the recording
    that the score was matched to.
    """
    # The path may bend the tempo by at most a factor of two either way, so the score is first
    # stretched to the length of the music; otherwise a movement played at half the score
    # file's nominal tempo cannot be aligned at all. The music is the stretch between the first
    # and last moments that are audible: a recording usually opens with silence and ends with
    # reverberation, and pinning the score's first note to the file's first second shifted
    # the whole opening (0.8 s on the piece with piano).
    t0, t1 = (0.0, len(y) / sr) if partial else sounding_span(y, sr)
    y = y[int(t0 * sr) : int(t1 * sr)]
    scale = 1.0 if partial else (len(y) / sr) / max(e for _, e, _ in score_notes)
    score_notes = [(s0 * scale, e0 * scale, p0) for s0, e0, p0 in score_notes]
    end = max(e for _, e, _ in score_notes)
    n_s = int(end * sr / HOP) + 1
    S = roll_chroma(score_notes, n_s)
    A = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    S = S / (np.linalg.norm(S, axis=0, keepdims=True) + 1e-6)
    A = A / (np.linalg.norm(A, axis=0, keepdims=True) + 1e-6)
    if onset_w:
        so = np.zeros(n_s)
        for s0, _, _ in score_notes:
            so[min(int(s0 * sr / HOP), n_s - 1)] = 1.0
        so = np.maximum(so, 0.5 * np.r_[so[1:], 0], 0.5 * np.r_[0, so[:-1]])
        ao = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)[: A.shape[1]]
        ao = np.clip(ao / (np.percentile(ao, 95) + 1e-9), 0, 1)
        S = np.vstack([S, onset_w * so[None, :]])
        A = np.vstack([A, onset_w * np.pad(ao, (0, A.shape[1] - len(ao)))[None, :]])
    D, wp = librosa.sequence.dtw(X=S + 1e-3, Y=A + 1e-3, metric="euclidean", subseq=partial, step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1]]))
    wp = wp[::-1]
    cost = float((D[wp[-1][0], wp[-1][1]] - (D[wp[0][0], wp[0][1]] if partial else 0.0)) / len(wp))
    st, at = wp[:, 0] * HOP / sr, wp[:, 1] * HOP / sr
    keep = np.r_[True, np.diff(st) > 0]
    st, at = st[keep], at[keep]
    if smooth:
        import scipy.ndimage as ndi

        trend = at[0] + (st - st[0]) * (at[-1] - at[0]) / max(st[-1] - st[0], 1e-9)
        at = np.maximum.accumulate(ndi.median_filter(at - trend, size=smooth, mode="nearest") + trend)

    at = at + t0

    def warp(t):
        return np.interp(np.asarray(t) * scale, st, at)

    warp.span = (float(at[0]), float(at[-1]))
    return warp, cost


def sounding_span(y, sr=amt.SR, floor_db=-40.0):
    """(first, last) second at which the recording is within `floor_db` of its loudest moment."""
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    loud = np.flatnonzero(20 * np.log10(rms / (rms.max() + 1e-12) + 1e-12) > floor_db)
    if not len(loud):
        return 0.0, len(y) / sr
    return float(loud[0] * HOP / sr), float(min((loud[-1] + 1) * HOP / sr, len(y) / sr))


def _note_roll(notes, n_frames, sr=amt.SR, lo=28, hi=104):
    """Frames x pitches picture of a set of notes: a strong mark where each note starts (so
    timing is sharp), a faint one while it lasts, and a faint copy folded to one octave (so a
    note written an octave off still helps)."""
    R = np.zeros((hi - lo + 12, n_frames), dtype=np.float32)
    for s0, e0, p0 in notes:
        if not lo <= p0 < hi:
            continue
        a = min(int(s0 * sr / HOP), n_frames - 1)
        b = min(max(int(e0 * sr / HOP), a + 1), n_frames)
        R[p0 - lo, a:b] += 0.25
        R[p0 - lo, max(a - 1, 0) : min(a + 2, n_frames)] += 1.0
        R[hi - lo + p0 % 12, a:b] += 0.15
    return R


def align_to_notes(score_notes, heard_notes, length_sec, sr=amt.SR, smooth=5):
    """Map score time to recording time by matching the score's notes to notes heard in the
    recording (from any note detector), instead of matching harmony.

    Harmony changes slowly in slow music, so a harmony-based path can slide within a chord;
    individual note starts pin the timing down. `heard_notes` are (start, end, pitch) in
    seconds and should come from a detector other than the transcription being judged.
    The score is laid over the stretch from the first heard note to the end of the last one,
    not over the whole file, so silence before the music or reverberation after it does not
    shift the opening or the close.
    Returns (warp function with .span, mean cost)."""
    t0 = min((s0 for s0, _, _ in heard_notes), default=0.0)
    t1 = max((e0 for _, e0, _ in heard_notes), default=length_sec)
    length_sec = t1 - t0
    heard_notes = [(s0 - t0, e0 - t0, p0) for s0, e0, p0 in heard_notes]
    scale = length_sec / max(e for _, e, _ in score_notes)
    scaled = [(s0 * scale, e0 * scale, p0) for s0, e0, p0 in score_notes]
    n = int(length_sec * sr / HOP) + 1
    S, A = _note_roll(scaled, n) + 1e-3, _note_roll(heard_notes, n) + 1e-3
    S /= np.linalg.norm(S, axis=0, keepdims=True)
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    D, wp = librosa.sequence.dtw(X=S, Y=A, metric="euclidean", step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1]]))
    wp = wp[::-1]
    cost = float(D[wp[-1][0], wp[-1][1]] / len(wp))
    st, at = wp[:, 0] * HOP / sr, wp[:, 1] * HOP / sr
    keep = np.r_[True, np.diff(st) > 0]
    st, at = st[keep], at[keep]
    if smooth:
        import scipy.ndimage as ndi

        trend = at[0] + (st - st[0]) * (at[-1] - at[0]) / max(st[-1] - st[0], 1e-9)
        at = np.maximum.accumulate(ndi.median_filter(at - trend, size=smooth, mode="nearest") + trend)

    at = at + t0

    def warp(t):
        return np.interp(np.asarray(t) * scale, st, at)

    warp.span = (float(at[0]), float(at[-1]))
    return warp, cost


def _coarse_roll(notes, n_frames, frame, lo=28, hi=104):
    """Frames x pitches picture for finding the large-scale layout: which pitches sound in each
    frame, with extra weight where a note starts."""
    R = np.zeros((hi - lo, n_frames), dtype=np.float32)
    for s0, e0, p0 in notes:
        if lo <= p0 < hi:
            a = min(int(s0 / frame), n_frames - 1)
            b = min(max(int(np.ceil(e0 / frame)), a + 1), n_frames)
            R[p0 - lo, a:b] += 0.5
            R[p0 - lo, a] += 1.0
    R += 1e-3
    return R / np.linalg.norm(R, axis=0, keepdims=True)


def layout_with_repeats(score_notes, heard_notes, frame=0.2, jump_cost=25.0, skip_cost=35.0, tempo_ratios=(1.0, 0.8, 0.65, 0.5, 1.25)):
    """Which stretch of the score each stretch of the recording plays, when the player may take
    repeats the score file does not write out, or skip ones it does.

    The score is followed through the recording as in an ordinary alignment, except that at any
    moment the player may jump to any other place in the score. A jump costs as much as
    `jump_cost` frames of complete mismatch, so it is taken only where what follows fits far
    better somewhere else: a repeated section saves hundreds of frames, a wrong note never
    pays for a jump. Jumping ahead costs more (`skip_cost`), because going back is what a
    repeat sign asks for while leaving music out is rare. The two costs rest on two pieces that
    pull opposite ways: with equal costs a noisy live quartet recording was fitted by replaying
    its exposition in place of the reprise, and with a skip cost of 50 a theme's return before
    the coda of a set of variations (back to the start, then ahead to the coda) was missed.
    Returns a list of (score start, score end, recording start, recording end)
    in seconds, one per stretch played straight through, and the mean cost per frame."""
    t0 = min(s for s, _, _ in heard_notes)
    t1 = max(e for _, e, _ in heard_notes)
    heard = [(s - t0, e - t0, p) for s, e, p in heard_notes]
    score_end = max(e for _, e, _ in score_notes)
    M = int((t1 - t0) / frame) + 1
    A = _coarse_roll(heard, M, frame)
    best = None
    for ratio in tempo_ratios:
        scale = ratio * (t1 - t0) / score_end
        N = int(score_end * scale / frame) + 1
        S = _coarse_roll([(s * scale, e * scale, p) for s, e, p in score_notes], N, frame)
        C = 1.0 - S.T @ A  # N x M, 0 = same pitches, 1 = nothing in common
        D = np.full((N, M), np.inf, dtype=np.float32)
        how = np.zeros((N, M), dtype=np.int8)
        came = np.zeros(M, dtype=np.int32)
        D[0, 0] = C[0, 0]
        for j in range(1, M):
            prev = D[:, j - 1]
            cand = np.full((4, N), np.inf, dtype=np.float32)
            cand[0, 1:] = prev[:-1]  # score and recording both move one frame
            cand[1, 2:] = prev[:-2]  # the score moves two (played faster)
            if j >= 2:
                cand[2, 1:] = D[:-1, j - 2] + C[1:, j - 1]  # the recording moves two (played slower)
            k = int(np.argmin(prev))
            came[j] = k
            cand[3, :] = prev[k] + skip_cost  # a jump from the best place so far: ahead (music left out)
            cand[3, : k + 1] = prev[k] + jump_cost  # or back (a repeat)
            choice = np.argmin(cand, axis=0)
            how[:, j] = choice
            D[:, j] = C[:, j] + cand[choice, np.arange(N)]
        i = int(np.argmin(D[:, M - 1]))
        cost = float(D[i, M - 1]) / M
        if best is None or cost < best[0]:
            path, j = [], M - 1
            while j > 0:
                path.append((i, j))
                h = how[i, j]
                if h == 0:
                    i, j = i - 1, j - 1
                elif h == 1:
                    i, j = i - 2, j - 1
                elif h == 2:
                    i, j = i - 1, j - 2
                else:
                    path.append(None)  # a jump happened before this frame
                    i, j = came[j], j - 1
            path.append((i, 0))
            best = (cost, path[::-1], scale)
    cost, path, scale = best
    runs, run = [], []
    for step in path:
        if step is None:
            runs.append(run)
            run = []
        else:
            run.append(step)
    runs.append(run)
    out = []
    for run in runs:
        if len(run) >= 2:
            out.append((run[0][0] * frame / scale, (run[-1][0] + 1) * frame / scale, t0 + run[0][1] * frame, t0 + (run[-1][1] + 1) * frame))
    return out, cost


def place_score(parts, heard_notes, layout=None, min_stretch=4.0):
    """Put a score's notes on the recording's clock, following repeats and cuts.

    The layout comes from layout_with_repeats; inside each stretch played straight through
    the notes are lined up as usual (align_to_notes). Returns ([(part name, [(start, end,
    pitch, score start)])], layout) with times in the recording's seconds; a note played
    twice appears twice."""
    everything = [n for _, notes in parts for n in notes]
    if layout is None:
        layout, _ = layout_with_repeats(everything, heard_notes)
    layout = [seg for seg in layout if seg[3] - seg[2] >= min_stretch]
    placed = [(name, []) for name, _ in parts]
    for s_lo, s_hi, a_lo, a_hi in layout:
        inside = [(s - s_lo, e - s_lo, p) for s, e, p in everything if s_lo - 1e-6 <= s < s_hi]
        heard = [(s - a_lo, e - a_lo, p) for s, e, p in heard_notes if a_lo - 0.5 <= s < a_hi + 0.5]
        heard = [(max(s, 0.0), e, p) for s, e, p in heard if e > 0]
        if len(inside) < 4 or len(heard) < 4:
            continue
        warp, _ = align_to_notes(inside, heard, a_hi - a_lo)
        for (name, notes), (_, out) in zip(parts, placed):
            for s, e, p in notes:
                if s_lo - 1e-6 <= s < s_hi:
                    out.append((float(warp(s - s_lo)) + a_lo, float(warp(min(e, s_hi) - s_lo)) + a_lo, p, s))
    for _, out in placed:
        out.sort()
    return placed, [[round(x, 1) for x in seg] for seg in layout]


def settle_parts(placed, heard_notes, window=20.0, reach=1.0, step=0.02, tol=0.08):
    """Let each part of the score slide a little against the others.

    A score file's parts can be out of step with one another by a fraction of a beat for a
    whole section (grace notes written in one staff and not the others do this in files made
    by LilyPond), while the alignment places the score as a whole. So each part is checked on
    its own, `window` seconds at a time: if moving it by up to `reach` seconds makes clearly
    more of its notes coincide with notes heard in the recording, it is moved. "Clearly" is at
    least a quarter more notes and at least five more, so a part that already fits stays put.
    The heard notes come from the built-in detector, not from the transcription being judged.
    Returns (placed with corrected times, list of the moves made)."""
    by_pitch = {}
    for s0, _, p0 in heard_notes:
        by_pitch.setdefault(p0, []).append(s0)
    by_pitch = {p0: np.sort(np.array(v)) for p0, v in by_pitch.items()}
    shifts = np.arange(-reach, reach + step / 2, step)
    out, moves = [], []
    for name, notes in placed:
        if not notes:
            out.append((name, notes))
            continue
        starts = np.array([n[0] for n in notes])
        delta = np.zeros(len(notes))
        t0, t1 = starts.min(), starts.max()
        edges = np.arange(t0, t1 + window, window)
        for lo, hi in zip(edges[:-1], edges[1:]):
            idx = np.flatnonzero((starts >= lo) & (starts < hi))
            if len(idx) < 12:
                continue
            counts = np.zeros(len(shifts), int)
            for i in idx:
                h = by_pitch.get(notes[i][2])
                if h is None:
                    continue
                near = h[(h > starts[i] - reach - tol) & (h < starts[i] + reach + tol)] - starts[i]
                if len(near):
                    counts += (np.abs(near[None, :] - shifts[:, None]) <= tol).any(axis=1)
            zero = counts[len(shifts) // 2]
            best = int(np.argmax(counts))
            if counts[best] >= 1.25 * zero and counts[best] - zero >= 5:
                top = np.flatnonzero(counts >= counts[best] - 1)  # the middle of the plateau
                top = top[np.abs(top - best) <= int(2 * tol / step)]
                d = float(shifts[int(round(top.mean()))])
                delta[idx] = d
                moves.append({"part": name, "from_sec": round(float(lo), 1), "to_sec": round(float(hi), 1), "moved_by_sec": round(d, 2), "notes_coinciding_before": int(zero), "after": int(counts[best]), "of": int(len(idx))})
        out.append((name, sorted((n[0] + d, n[1] + d, n[2], n[3]) for n, d in zip(notes, delta))))
    return out, moves


def settle_octaves(placed, heard_notes, run=8, tol=0.15):
    """Move stretches of a single-line part that the recording hears an octave away.

    A score read from pages loses its 8va lines, and an edition may print a passage an octave
    from where it is played. For a part that is one line (fewer than 15% of its notes overlap
    another of its notes) each note is checked against the notes heard: at its written pitch,
    an octave up, an octave down. Where, in `run` consecutive notes, at least five are heard at
    the same octave away and that is more than twice those heard as written plus two, the
    stretch is moved. A sound an octave away does not count where the score has a note there
    in any part: without that, a line doubled in octaves by another part (a right hand over a
    left hand, a second violin under a first) was moved onto its double. Parts with chords
    are left alone for the same reason within one part. Returns (placed, list of the moves
    made)."""
    by_pitch = {}
    for s0, _, p0 in heard_notes:
        by_pitch.setdefault(p0, []).append(s0)
    by_pitch = {p0: np.sort(np.array(v)) for p0, v in by_pitch.items()}

    def has(p0, t, among=by_pitch):
        h = among.get(p0)
        return h is not None and bool(np.any(np.abs(h - t) <= tol))

    written = {}
    for _, notes in placed:
        for s0, _, p0, _ in notes:
            written.setdefault(p0, []).append(s0)
    written = {p0: np.sort(np.array(v)) for p0, v in written.items()}

    out, moves = [], []
    for name, notes in placed:
        notes = sorted(notes)
        overlapping = sum(1 for a, b in zip(notes, notes[1:]) if b[0] < a[1] - 0.05)
        if len(notes) < run or overlapping > 0.15 * len(notes):
            out.append((name, notes))
            continue
        # a sound an octave away that the score itself has there (another part doubling this one
        # in octaves) is that part's note, and says nothing about this one
        m = np.array([[has(p0, s0), has(p0 + 12, s0) and not has(p0 + 12, s0, written), has(p0 - 12, s0) and not has(p0 - 12, s0, written)] for s0, _, p0, _ in notes])
        shift = np.zeros(len(notes), int)
        for col, by in ((1, 12), (2, -12)):
            for i in range(len(notes) - run + 1):
                w = m[i : i + run]
                if w[:, col].sum() >= 5 and w[:, col].sum() >= 2 * w[:, 0].sum() + 2:
                    shift[i : i + run] = by
        i = 0
        while i < len(notes):
            if shift[i]:
                j = i
                while j < len(notes) and shift[j] == shift[i]:
                    j += 1
                moves.append({"part": name, "from_sec": round(notes[i][0], 1), "to_sec": round(notes[j - 1][0], 1), "notes": j - i, "moved_by_semitones": int(shift[i])})
                i = j
            else:
                i += 1
        out.append((name, [(s0, e0, p0 + int(d), q0) for (s0, e0, p0, q0), d in zip(notes, shift)]))
    return out, moves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score")
    ap.add_argument("audio")
    ap.add_argument("out")
    ap.add_argument("--parts", default="0,1")
    ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--min-ms", type=float, default=58.0)
    ap.add_argument("--partial", action="store_true", help="the score covers only part of the recording")
    ap.add_argument("--check-overtones", action="store_true", help="remove notes the recording says are only an overtone of a lower note")
    ap.add_argument("--no-stereo", action="store_true", help="ignore left/right position even when the recording is stereo")
    ap.add_argument("--keep-rewrites", action="store_true", help="do not join a held note that the detector wrote twice")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    parts = read_score(args.score)
    print("score staves:", [(i, n, len(notes)) for i, (n, notes) in enumerate(parts)])
    vi = [int(x) for x in args.parts.split(",")]
    y = amt.load_mono(args.audio)
    warp, cost = align([n for _, notes in parts for n in notes], y, onset_w=1.0, smooth=9, partial=args.partial)
    lo, hi = warp.span

    truth, others = [], []
    for i, (_, notes) in enumerate(parts):
        for s, e, p in notes:
            row = dict(start=float(warp(s)), end=float(warp(e)), pitch=p, player=vi.index(i) if i in vi else -1)
            (truth if i in vi else others).append(row)
    truth.sort(key=lambda g: g["start"])

    raw = amt.poly_notes(args.audio, fmin=185.0, fmax=4200.0, min_ms=args.min_ms)
    if not args.keep_rewrites:
        raw = amt.merge_held(raw, y)
    if args.check_overtones:
        raw = amt.drop_checked_overtones(raw, y)
    A, B, how = duet.split_parts(list(raw), args.audio, use_stereo=not args.no_stereo)
    A, B = duet.trim_tails(A), duet.trim_tails(B)
    A = [n for n in A if lo - args.tol <= n.start <= hi + args.tol]  # judge only where the score reaches
    B = [n for n in B if lo - args.tol <= n.start <= hi + args.tol]
    final = A + B
    label = {id(n): 0 for n in A} | {id(n): 1 for n in B}
    eval_urmp.TOL = args.tol
    m = eval_urmp.match(truth, final)
    found, used = {r for r, _ in m}, {e for _, e in m}
    agree = sum(1 for r, e in m if truth[r]["player"] == label[id(final[e])])
    extra = [n for j, n in enumerate(final) if j not in used]
    from_other = sum(1 for n in extra if any(abs(o["start"] - n.start) <= args.tol and o["pitch"] == n.pitch for o in others))
    high_blips = sum(1 for n in extra if n.dur < 0.15 and n.pitch >= 84)
    in_range = [g for g in truth if g["pitch"] >= 55]
    report = {
        "how_parts_were_split": how,
        "alignment_cost": cost,
        "recording_seconds_covered_by_score": [round(lo, 1), round(hi, 1)],
        "recording_length_sec": round(len(y) / amt.SR, 1),
        "violin_notes_in_score": len(truth),
        "found": len(m) / max(len(truth), 1),
        "written_notes_that_are_in_violin_parts": len(m) / max(len(final), 1),
        "right_player": max(agree, len(m) - agree) / max(len(m), 1),
        "extra_notes": len(extra),
        "extra_notes_that_are_another_staff": from_other,
        "extra_short_notes_above_C6": high_blips,
    }
    for k, name in enumerate(parts[i][0] for i in vi):
        idx = [i for i, g in enumerate(truth) if g["player"] == k]
        report["found_in_%s_(staff %d)" % (name, vi[k])] = sum(i in found for i in idx) / max(len(idx), 1)
    print(json.dumps(report, indent=1))
    (out / "score_check.json").write_text(json.dumps(report, indent=1))
    return truth, warp


if __name__ == "__main__":
    main()
