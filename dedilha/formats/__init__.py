# Copyright (c) 2026 Matheus Palmeira Leite Rocha
# SPDX-License-Identifier: MIT

"""Readers and writers of the file formats that Dedilha supports: CSV tables of notes
(table), MIDI files (midi) and MusicXML scores (musicxml). Each module is imported only when
used, so that MIDI's dependency, mido, is needed only for MIDI files."""
