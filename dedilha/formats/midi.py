# Copyright (c) 2026 Matheus Palmeira Leite Rocha
# SPDX-License-Identifier: MIT

"""MIDI files: one track per hand (requires mido)."""

from pathlib import Path

import mido

from ..model import LEFT, RIGHT, Note


def read(path: str | Path, rh_track: int | None = None, lh_track: int | None = None) -> list[Note]:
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
