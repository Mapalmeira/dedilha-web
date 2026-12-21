# Copyright (c) 2026 Matheus Palmeira Leite Rocha
# SPDX-License-Identifier: MIT

"""Dedilha: piano fingerings for a list of notes.

    from dedilha import Dedilha
    from dedilha.formats import midi
    notes = midi.read("piece.mid")
    fingers = Dedilha().fingering(notes)    # one finger per note, 1 = thumb ... 5 = little finger

The model (model.py) works on notes, whatever their source; dedilha.formats reads and writes
CSV tables, MIDI files and MusicXML scores, and `python -m dedilha` runs the model on a file
(see __main__.py). Requires numpy and onnxruntime, and mido for MIDI files.
"""

from .model import FEATURES, LEFT, RIGHT, Dedilha, Note, merge_repeated

__all__ = ["Dedilha", "FEATURES", "LEFT", "Note", "RIGHT", "merge_repeated"]
