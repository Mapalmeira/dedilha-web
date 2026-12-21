# Copyright (c) 2026 Matheus Palmeira Leite Rocha
# SPDX-License-Identifier: MIT

"""CSV tables of notes, one row per note: onset,offset,pitch,name,hand,finger.

A table is also the way to give Dedilha notes from any other source: read needs only the
columns onset and offset (seconds), pitch (MIDI number) and hand (R or L), in any order.
"""

import csv
from pathlib import Path

from ..model import LEFT, RIGHT, Note

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
COLUMNS = ("onset", "offset", "pitch", "hand")


def note_name(pitch: int) -> str:
    return f"{NAMES[pitch % 12]}{pitch // 12 - 1}"


def read(path: str | Path) -> list[Note]:
    """Notes of a table with at least the columns onset, offset, pitch and hand."""
    with open(path, newline="") as f:
        rows = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (rows.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(missing)}; expected {', '.join(COLUMNS)}")
        notes = []
        for line, row in enumerate(rows, start=2):
            hand = row["hand"].strip().upper()
            if hand not in (RIGHT, LEFT):
                raise ValueError(f"{path}, line {line}: hand must be {RIGHT} or {LEFT}, not {row['hand']!r}")
            notes.append(Note(float(row["onset"]), float(row["offset"]), int(row["pitch"]), hand))
    return sorted(notes, key=lambda n: (n.onset, n.pitch))


def write(notes: list[Note], path: str | Path) -> None:
    lines = ["onset,offset,pitch,name,hand,finger"]
    for n in sorted(notes, key=lambda n: (n.onset, n.pitch)):
        lines.append(f"{n.onset:.6f},{n.offset:.6f},{n.pitch},{note_name(n.pitch)},{n.hand},{n.finger}")
    Path(path).write_text("\n".join(lines) + "\n")
