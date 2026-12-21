# Copyright (c) 2026 Matheus Palmeira Leite Rocha
# SPDX-License-Identifier: MIT

"""Dedilha: piano fingerings for MIDI files.

A transformer network gives every note a probability for each finger, and a decoder chooses
the fingering of each hand that best combines those probabilities with ergonomic rules.
See README.md for the input the model expects and the output it writes.

Command line:
    python dedilha.py piece.mid        # writes piece.fingering.csv

Python:
    from dedilha import Dedilha, read_midi
    notes = read_midi("piece.mid")
    fingers = Dedilha().fingering(notes)

Requires numpy, mido and onnxruntime.
"""

import argparse
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import mido
import numpy as np
import onnxruntime as ort

RIGHT, LEFT = "R", "L"
HERE = Path(__file__).resolve().parent


@dataclass
class Note:
    onset: float  # seconds
    offset: float  # seconds
    pitch: int  # MIDI number
    hand: str  # RIGHT or LEFT
    finger: int = 0  # 1 (thumb) to 5 (little finger); 0 = none


# ------------------------------------------------------------------------------ keyboard
# The left hand is mirrored onto the right hand around D4 (MIDI 62): the keyboard is
# symmetric there, so black keys map to black keys and one right-hand model serves both.

MIRROR_AXIS = 124
BLACK = np.array([p % 12 in (1, 3, 6, 8, 10) for p in range(128)])
CHORD_TOLERANCE = 0.03  # seconds; onsets closer than this to a chord's first onset join it


def mirror(pitch: int) -> int:
    return MIRROR_AXIS - pitch


def group_onsets(notes: list[Note]) -> list[list[int]]:
    """Indices of notes (sorted by onset) grouped into chords; each chord sorted by pitch."""
    groups: list[list[int]] = []
    start = None
    for i, n in enumerate(notes):
        if start is None or n.onset - start > CHORD_TOLERANCE:
            groups.append([i])
            start = n.onset
        else:
            groups[-1].append(i)
    return [sorted(g, key=lambda i: notes[i].pitch) for g in groups]


def merge_repeated(notes: list[Note]) -> tuple[list[Note], list[int]]:
    """Notes of one hand that strike the same key at the same moment, as when two voices of a
    score share a note, merged into one note held until the last of them ends. Returns the
    merged notes and, for each input note, the index of its merged note. The network rarely
    met such repeated notes in training and fingers them poorly, so they are merged first."""
    merged: list[Note] = []
    where: list[int] = []
    first: dict[tuple, int] = {}
    for n in notes:
        key = (n.hand, n.pitch, round(n.onset, 6))
        if key in first:
            m = merged[first[key]]
            m.offset = max(m.offset, n.offset)
        else:
            first[key] = len(merged)
            merged.append(Note(n.onset, n.offset, n.pitch, n.hand))
        where.append(first[key])
    return merged, where


# ------------------------------------------------------------------------------ MIDI


def read_midi(path: str | Path, rh_track: int | None = None, lh_track: int | None = None) -> list[Note]:
    """Notes of a MIDI file with one track per hand.

    By default the first track with notes is the right hand and the second the left, as
    notation software exports a piano grand staff."""
    mid = mido.MidiFile(str(path))
    tempo_map = _tempo_map(mid)
    tracks = [_track_notes(t, mid.ticks_per_beat, tempo_map) for t in mid.tracks]
    with_notes = [i for i, t in enumerate(tracks) if t]
    if rh_track is None or lh_track is None:
        if len(with_notes) < 2:
            raise ValueError(f"{path}: expected two tracks with notes, one per hand; found {len(with_notes)}")
        rh_track, lh_track = with_notes[0], with_notes[1]
    notes = [Note(on, off, p, RIGHT) for on, off, p in tracks[rh_track]]
    notes += [Note(on, off, p, LEFT) for on, off, p in tracks[lh_track]]
    return sorted(notes, key=lambda n: (n.onset, n.pitch))


def _tempo_map(mid: mido.MidiFile) -> list[tuple[int, int]]:
    changes = []
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                changes.append((tick, msg.tempo))
    return sorted(changes) or [(0, 500000)]


def _seconds(tick: int, tpb: int, tempo_map: list[tuple[int, int]]) -> float:
    seconds, last_tick, tempo = 0.0, 0, 500000
    for change_tick, change_tempo in tempo_map:
        if change_tick >= tick:
            break
        seconds += mido.tick2second(change_tick - last_tick, tpb, tempo)
        last_tick, tempo = change_tick, change_tempo
    return seconds + mido.tick2second(tick - last_tick, tpb, tempo)


def _track_notes(track: mido.MidiTrack, tpb: int, tempo_map) -> list[tuple[float, float, int]]:
    tick, active, out = 0, {}, []
    for msg in track:
        tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active.setdefault(msg.note, []).append(tick)
        elif msg.type in ("note_off", "note_on") and active.get(msg.note):
            out.append((active[msg.note].pop(0), tick, msg.note))
    return [(_seconds(a, tpb, tempo_map), _seconds(b, tpb, tempo_map), p) for a, b, p in sorted(out)]


# ------------------------------------------------------------------------------ features

FEATURES = ["pitch", "black", "interval", "delta_rel", "duration_rel", "chord_size", "chord_index", "hand"]
MAX_INTERVAL = 24  # semitones; larger intervals are clipped
NO_PREVIOUS = 2 * MAX_INTERVAL + 1  # interval value of a hand's first note
N_REL = 19  # buckets of relative timing
REL_WINDOW = 16  # gaps on each side of the running median
MAX_CHORD = 6


def encode_hand(notes: list[Note], hand: str) -> tuple[list[Note], np.ndarray]:
    """One hand's notes in the order the network reads them, and their features (n, 8).

    Notes are sorted by onset, then by pitch in right-hand coordinates, so a left-hand chord
    is read from the top down."""
    rh_pitch = mirror if hand == LEFT else (lambda p: p)
    ordered = sorted((n for n in notes if n.hand == hand), key=lambda n: (n.onset, rh_pitch(n.pitch)))
    n = len(ordered)
    x = np.zeros((n, len(FEATURES)), dtype=np.int64)
    if n == 0:
        return ordered, x
    onset = np.array([m.onset for m in ordered])
    duration = np.array([m.offset for m in ordered]) - onset
    pitch = np.array([rh_pitch(m.pitch) for m in ordered], dtype=np.int64)

    group = np.zeros(n, dtype=np.int64)  # chord number of each note
    g, start = 0, onset[0]
    for i, t in enumerate(onset.tolist()):
        if t - start > CHORD_TOLERANCE:
            g, start = g + 1, t
        group[i] = g
    sizes = np.bincount(group)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    by_pitch = np.lexsort((pitch, group))
    rank = np.empty(n, dtype=np.int64)
    rank[by_pitch] = np.arange(n) - starts[group[by_pitch]]

    interval = np.full(n, NO_PREVIOUS, dtype=np.int64)
    gap = np.zeros(n)
    if n > 1:
        interval[1:] = np.clip(np.diff(pitch), -MAX_INTERVAL, MAX_INTERVAL) + MAX_INTERVAL
        gap[1:] = np.diff(onset)
    typical = _typical_gap(onset[starts])[group]

    x[:, 0] = pitch
    x[:, 1] = BLACK[pitch]
    x[:, 2] = interval
    x[:, 3] = np.where(gap < 0.01, 0, _relative_bucket(gap / typical))
    x[:, 4] = _relative_bucket(duration / typical)
    x[:, 5] = np.minimum(sizes[group], MAX_CHORD)
    x[:, 6] = np.minimum(rank, MAX_CHORD - 1)
    x[:, 7] = int(hand == LEFT)
    return ordered, x


def _typical_gap(chord_onset: np.ndarray) -> np.ndarray:
    """Running median of the gaps between consecutive chords, one value per chord."""
    gaps = np.diff(chord_onset)
    if len(gaps) == 0:
        return np.full(len(chord_onset), 0.5)
    padded = np.pad(gaps, REL_WINDOW, mode="edge")
    median = np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * REL_WINDOW + 1), axis=1)
    return np.clip(np.concatenate([median, median[-1:]]), 0.03, 4.0)


def _relative_bucket(ratio: np.ndarray) -> np.ndarray:
    """Half-octave buckets of a ratio to the typical gap, 1 to 18; 0 is reserved."""
    b = np.round(2 * np.log2(np.maximum(ratio, 1e-6))) + 9
    return np.clip(b, 1, N_REL - 1).astype(np.int64)


# ------------------------------------------------------------------------------ ergonomic rules
# Parncutt et al. (1997), extended to chords. Each rule counts points; the cost is their
# weighted sum. Everything is computed for the right hand, on mirrored left-hand notes.

# Right-hand spans in semitones from finger lo to finger hi:
# (MinPrac, MinComf, MinRel, MaxRel, MaxComf, MaxPrac); Parncutt et al. (1997), Table 2.
_SPANS = {
    (1, 2): (-5, -3, 1, 5, 8, 10),
    (1, 3): (-4, -2, 3, 7, 10, 12),
    (1, 4): (-3, -1, 5, 9, 12, 14),
    (1, 5): (-1, 1, 7, 10, 13, 15),
    (2, 3): (1, 1, 1, 2, 3, 5),
    (2, 4): (1, 1, 3, 4, 5, 7),
    (2, 5): (2, 2, 5, 6, 8, 10),
    (3, 4): (1, 1, 1, 2, 2, 4),
    (3, 5): (1, 1, 3, 4, 5, 7),
    (4, 5): (1, 1, 1, 2, 3, 5),
}
SPAN = np.zeros((6, 6, 6))
for (_lo, _hi), _row in _SPANS.items():
    SPAN[_lo, _hi] = _row
MIN_PRAC, MIN_COMF, MIN_REL, MAX_REL, MAX_COMF, MAX_PRAC = range(6)

WEIGHTS = {
    "chord_stretch": 4.0,  # semitones outside the comfortable span, within a chord
    "chord_span": 2.0,  # semitones outside the relaxed span (doubled without the thumb)
    "chord_impractical": 20.0,  # semitones outside the practical span
    "weak_finger": 1.0,  # finger 4 or 5
    "thumb_on_black": 1.0,
    "stretch": 2.0,  # the same three span rules between consecutive chords
    "span": 1.0,
    "impractical": 10.0,
    "same_finger_shift": 15.0,  # the same finger moves to another key
    "same_finger_distance": 1.0,  # semitones it moves
    "three_to_four": 1.0,  # finger 3 followed by 4
    "four_on_black": 1.0,  # 3 on white and 4 on black, consecutively
    "thumb_black_change": 2.0,  # thumb on black next to a white key
    "five_black_change": 2.0,  # finger 5 on black next to a white key
    "pass_same_level": 1.0,  # thumb passage white-white or black-black
    "pass_thumb_on_black": 3.0,  # thumb passage with the thumb on black, the finger on white
    "position_change": 1.0,  # over three chords: 1st and 3rd outside the comfortable span
    "position_change_size": 1.0,  # semitones by which that span leaves the comfortable range
    "three_four_five": 1.0,  # fingers 3, 4 and 5 consecutively, in any order
    "held_finger_reused": 100.0,  # a finger still holding a key strikes another
}
RULES = list(WEIGHTS)
R = {name: i for i, name in enumerate(RULES)}
W = np.array([WEIGHTS[name] for name in RULES])
LEGATO_GAP = 0.05  # seconds of silence still counted as legato
RELAX_SPAN = 0.5  # seconds of silence over which transition costs fade
MIN_RELAX = 0.1  # transition costs never fade below this factor


def _span_rules(f1, f2, d):
    """(stretch, span, impractical) for finger f1 on a key, then f2 on a key d semitones higher."""
    lo, hi = np.minimum(f1, f2), np.maximum(f1, f2)
    dd = np.where(f1 < f2, d, -d)  # interval from the lower finger to the higher
    t = SPAN[lo, hi]
    below = lambda k: np.maximum(0.0, t[..., k] - dd)  # noqa: E731
    above = lambda k: np.maximum(0.0, dd - t[..., k])  # noqa: E731
    valid = (f1 != f2) & (f1 > 0) & (f2 > 0)
    stretch = below(MIN_COMF) + above(MAX_COMF)
    span = (below(MIN_REL) + above(MAX_REL)) * np.where(lo == 1, 1.0, 2.0)
    impractical = below(MIN_PRAC) + above(MAX_PRAC)
    return stretch * valid, span * valid, impractical * valid


def _chord_rules(fingers, pitches, black):
    """Points of each candidate assignment (S, k) of fingers to one chord's k keys."""
    out = np.zeros((fingers.shape[0], len(RULES)))
    out[:, R["weak_finger"]] = (fingers >= 4).sum(1)
    out[:, R["thumb_on_black"]] = ((fingers == 1) & black).sum(1)
    k = fingers.shape[1]
    if k > 1:
        i, j = np.triu_indices(k, 1)
        f1, f2 = fingers[:, i], fingers[:, j]
        stretch, span, impractical = _span_rules(f1, f2, pitches[j] - pitches[i])
        out[:, R["chord_stretch"]] = stretch.sum(1)
        out[:, R["chord_span"]] = span.sum(1)
        out[:, R["chord_impractical"]] = impractical.sum(1)
    return out


def _transition_rules(fa, fb, a: "Chord", b: "Chord", relax: float):
    """Points of moving from chord a to chord b, for every pair of assignments: (Sa, Sb, rules)."""
    f1, f2 = fa[:, None, :, None], fb[None, :, None, :]
    p1, p2 = a.pitch[None, None, :, None], b.pitch[None, None, None, :]
    b1, b2 = a.black[None, None, :, None], b.black[None, None, None, :]
    d = p2 - p1
    stretch, span, impractical = _span_rules(f1, f2, d)
    same = (f1 == f2) & (d != 0)
    lo, hi = np.minimum(f1, f2), np.maximum(f1, f2)
    passage = (lo == 1) & (hi > 1) & (np.where(f1 < f2, d, -d) < 0)
    thumb_key_black = np.where(f1 == 1, b1, b2)
    other_key_black = np.where(f1 == 1, b2, b1)
    points = {
        "stretch": stretch,
        "span": span,
        "impractical": impractical,
        "same_finger_shift": same,
        "same_finger_distance": same * np.abs(d),
        "three_to_four": (f1 == 3) & (f2 == 4),
        "four_on_black": ((f1 == 3) & ~b1 & (f2 == 4) & b2) | ((f1 == 4) & b1 & (f2 == 3) & ~b2),
        "thumb_black_change": (b2 & (f2 == 1) & ~b1) | (b1 & (f1 == 1) & ~b2),
        "five_black_change": (b2 & (f2 == 5) & ~b1) | (b1 & (f1 == 5) & ~b2),
        "pass_same_level": passage & (b1 == b2),
        "pass_thumb_on_black": passage & thumb_key_black & ~other_key_black,
    }
    out = np.zeros((fa.shape[0], fb.shape[0], len(RULES)))
    n_pairs = len(a.pitch) * len(b.pitch)
    for name, value in points.items():
        out[..., R[name]] = relax * value.sum((2, 3)) / n_pairs
    out[..., R["held_finger_reused"]] = (same & a.held[None, None, :, None]).sum((2, 3))
    return out


def _triple_rules(f0, f1, f2, a: "Chord", b: "Chord", c: "Chord", relax: float):
    """Parncutt's three-note rules over chords a, b, c: (S0, S1, S2, rules).

    The hand changes position when the first and third notes span more than the comfortable
    range of their fingers; the change is full when, in addition, the thumb plays a middle
    note lying between them and the span exceeds the practical range."""
    shape = (f0.shape[0], f1.shape[0], f2.shape[0], len(a.pitch), len(b.pitch), len(c.pitch))
    g0 = f0[:, None, None, :, None, None]
    g1 = f1[None, :, None, None, :, None]
    g2 = f2[None, None, :, None, None, :]
    p0 = a.pitch[None, None, None, :, None, None]
    p1 = b.pitch[None, None, None, None, :, None]
    p2 = c.pitch[None, None, None, None, None, :]
    lo, hi = np.minimum(g0, g2), np.maximum(g0, g2)
    d = p2 - p0
    dd = np.where(g0 <= g2, d, -d)
    t = SPAN[lo, hi]
    outside = lambda k_lo, k_hi: np.maximum(0.0, t[..., k_lo] - dd) + np.maximum(0.0, dd - t[..., k_hi])  # noqa: E731
    size = outside(MIN_COMF, MAX_COMF)
    change = size > 0
    between = (np.minimum(p0, p2) < p1) & (p1 < np.maximum(p0, p2))
    full = change & (g1 == 1) & between & (outside(MIN_PRAC, MAX_PRAC) > 0)
    fingers = np.sort(np.broadcast_arrays(g0, g1, g2), axis=0)
    three_four_five = (fingers[0] == 3) & (fingers[1] == 4) & (fingers[2] == 5)
    n = shape[3] * shape[4] * shape[5]
    out = np.zeros(shape[:3] + (len(RULES),))
    for name, value in (("position_change", change.astype(float) + full), ("position_change_size", size),
                        ("three_four_five", three_four_five)):
        out[..., R[name]] = relax * np.broadcast_to(value, shape).sum((3, 4, 5)) / n
    return out


@dataclass
class Chord:
    """Notes of one hand starting together, in right-hand coordinates."""

    notes: list[int]  # indices into the hand's notes
    slot: np.ndarray  # index of each note's key in `pitch` (-1: left without a finger)
    pitch: np.ndarray  # distinct keys, ascending
    black: np.ndarray
    onset: float
    offset: float  # latest offset of its notes
    held: np.ndarray  # whether each key is still held when the next chord starts


def _chords(notes: list[Note], hand: str) -> list[Chord]:
    """One hand's notes (sorted by onset) as chords. A chord of more than five distinct keys
    keeps the four lowest and the highest; its other notes get no finger."""
    chords = []
    for idx in group_onsets(notes):
        pitches = [mirror(notes[i].pitch) if hand == LEFT else notes[i].pitch for i in idx]
        distinct = sorted(set(pitches))
        if len(distinct) > 5:
            distinct = distinct[:4] + distinct[-1:]
        chords.append(Chord(
            notes=idx,
            slot=np.array([distinct.index(p) if p in distinct else -1 for p in pitches]),
            pitch=np.array(distinct, dtype=float),
            black=BLACK[np.array(distinct)],
            onset=min(notes[i].onset for i in idx),
            offset=max(notes[i].offset for i in idx),
            held=np.zeros(len(distinct), dtype=bool),
        ))
    for prev, cur in zip(chords, chords[1:]):
        for i, s in zip(prev.notes, prev.slot):
            if s >= 0 and notes[i].offset > cur.onset + CHORD_TOLERANCE:
                prev.held[s] = True
    return chords


def _relax(prev: Chord, cur: Chord) -> float:
    """Factor by which a rest between two chords lowers the cost of moving between them."""
    gap = cur.onset - prev.offset
    if gap <= LEGATO_GAP:
        return 1.0
    return float(np.clip(1 - (gap - LEGATO_GAP) / RELAX_SPAN, MIN_RELAX, 1.0))


# every assignment of k distinct fingers to k ascending keys, with the fingers ascending too;
# a chord can therefore never use one finger on two keys, so no rule needs to penalise it
STATES = {k: np.array(list(combinations(range(1, 6), k))) for k in range(1, 6)}


def decode(notes: list[Note], note_costs: np.ndarray, rule_scale: float) -> list[int]:
    """Fingering of minimum total cost for both hands: note_costs[i, f] (-log p of finger f
    for note i; column 0 unused) plus rule_scale times the ergonomic cost. One finger per
    note, aligned with `notes`; 0 for a note left without a finger."""
    fingers = [0] * len(notes)
    for hand in (RIGHT, LEFT):
        idx = [i for i in sorted(range(len(notes)), key=lambda i: (notes[i].onset, notes[i].pitch)) if notes[i].hand == hand]
        hand_fingers = _decode_hand([notes[i] for i in idx], hand, note_costs[idx], rule_scale)
        for i, f in zip(idx, hand_fingers):
            fingers[i] = f
    return fingers


def _decode_hand(notes: list[Note], hand: str, note_costs: np.ndarray, rule_scale: float) -> list[int]:
    """Second-order Viterbi over chords: a state is the pair of assignments of two consecutive chords."""
    chords = _chords(notes, hand)
    if not chords:
        return []
    w = W * rule_scale
    states = [STATES[len(c.pitch)] for c in chords]
    unary = [_chord_rules(s, c.pitch, c.black) @ w for s, c in zip(states, chords)]
    for u, st, c in zip(unary, states, chords):
        for i, slot in zip(c.notes, c.slot):
            if slot >= 0:
                u += note_costs[i, st[:, slot]]
    if len(chords) == 1:
        best = [int(unary[0].argmin())]
    else:
        relax = [1.0] + [_relax(a, b) for a, b in zip(chords, chords[1:])]

        def move(t):  # cost of moving from chord t-1 to chord t: (S_{t-1}, S_t)
            return _transition_rules(states[t - 1], states[t], chords[t - 1], chords[t], relax[t]) @ w

        # value[a, b]: least cost of chords 0..t with chord t-1 in state a and chord t in state b
        value = unary[0][:, None] + move(1) + unary[1][None, :]
        back = []
        for t in range(2, len(chords)):
            triple = _triple_rules(states[t - 2], states[t - 1], states[t], chords[t - 2], chords[t - 1], chords[t],
                                   min(relax[t - 1], relax[t])) @ w
            total = value[:, :, None] + triple + move(t)[None, :, :] + unary[t][None, None, :]
            back.append(total.argmin(0))
            value = total.min(0)
        a, b = np.unravel_index(int(value.argmin()), value.shape)
        best = [int(b), int(a)]
        for bp in reversed(back):
            best.append(int(bp[best[-1], best[-2]]))
        best.reverse()
    out = [0] * len(notes)
    for c, s, st in zip(chords, best, states):
        for i, slot in zip(c.notes, c.slot):
            if slot >= 0:
                out[i] = int(st[s][slot])
    return out


# ------------------------------------------------------------------------------ model


class Dedilha:
    """The network (ONNX) and the settings in config.json next to it."""

    def __init__(self, model: str | Path = HERE / "model.onnx"):
        model = Path(model)
        config = json.loads((model.parent / "config.json").read_text())
        if config["features"] != FEATURES:
            raise ValueError(f"{model}: unexpected features {config['features']}")
        self.window, self.stride, self.rule_scale = config["window"], config["stride"], config["rule_scale"]
        self.session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        """(n, 5) finger probabilities of one hand's features (n, 8). Long sequences are read in
        overlapping windows, and each note's probabilities are averaged over its windows."""
        n = len(x)
        starts = list(range(0, max(n - self.window, 0) + 1, self.stride))
        if starts[-1] + self.window < n:
            starts.append(n - self.window)
        probs, counts = np.zeros((n, 5)), np.zeros((n, 1))
        for s in starts:
            e = min(s + self.window, n)
            probs[s:e] += self.session.run(None, {"features": x[None, s:e]})[0][0]
            counts[s:e] += 1
        return probs / counts

    def fingering(self, notes: list[Note], rule_scale: float | None = None) -> list[int]:
        """One finger (1 = thumb ... 5 = little finger) per note, aligned with `notes`.
        rule_scale weighs the ergonomic rules against the network (default from config.json);
        0 takes each note's most likely finger. Notes that repeat a key already struck at the
        same moment get the same finger (see merge_repeated)."""
        merged, where = merge_repeated(notes)
        fingers = self._fingering(merged, rule_scale)
        return [fingers[j] for j in where]

    def _fingering(self, notes: list[Note], rule_scale: float | None) -> list[int]:
        scale = self.rule_scale if rule_scale is None else rule_scale
        position = {id(n): i for i, n in enumerate(notes)}
        costs = np.zeros((len(notes), 6))
        for hand in (RIGHT, LEFT):
            ordered, x = encode_hand(notes, hand)
            if ordered:
                idx = [position[id(n)] for n in ordered]
                costs[idx, 1:] = -np.log(np.maximum(self.probabilities(x), 1e-6))
        if scale == 0:
            return [int(f) for f in costs[:, 1:].argmin(1) + 1]
        return decode(notes, costs, scale)


# ------------------------------------------------------------------------------ output

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]


def note_name(pitch: int) -> str:
    return f"{NAMES[pitch % 12]}{pitch // 12 - 1}"


def write_csv(notes: list[Note], path: str | Path) -> None:
    lines = ["onset,offset,pitch,name,hand,finger"]
    for n in sorted(notes, key=lambda n: (n.onset, n.pitch)):
        lines.append(f"{n.onset:.6f},{n.offset:.6f},{n.pitch},{note_name(n.pitch)},{n.hand},{n.finger}")
    Path(path).write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Piano fingerings for a MIDI file with one track per hand.")
    parser.add_argument("midi", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="output CSV file (default: <midi>.fingering.csv)")
    parser.add_argument("--rh-track", type=int, help="number of the right-hand track, from 0 (with --lh-track)")
    parser.add_argument("--lh-track", type=int, help="number of the left-hand track, from 0 (with --rh-track)")
    parser.add_argument("--rule-scale", type=float, help="weight of the ergonomic rules (default 0.3; 0 = network alone)")
    parser.add_argument("--model", type=Path, default=HERE / "model.onnx", help="ONNX model, with config.json beside it")
    args = parser.parse_args()
    if (args.rh_track is None) != (args.lh_track is None):
        parser.error("--rh-track and --lh-track must be given together")

    notes = read_midi(args.midi, args.rh_track, args.lh_track)
    for note, finger in zip(notes, Dedilha(args.model).fingering(notes, args.rule_scale)):
        note.finger = finger
    out = args.output or args.midi.with_suffix(".fingering.csv")
    write_csv(notes, out)
    print(f"fingering of {len(notes)} notes written to {out}")


if __name__ == "__main__":
    main()
