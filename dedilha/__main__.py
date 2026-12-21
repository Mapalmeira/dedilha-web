# Copyright (c) 2026 Matheus Palmeira Leite Rocha
# SPDX-License-Identifier: MIT

"""Command line: python -m dedilha FILE, from the folder that holds the dedilha folder.

The format of FILE follows its extension:
    piece.mid        -> piece.fingering.csv       a MIDI file, one track per hand
    piece.musicxml   -> piece.fingered.musicxml   a MusicXML score (also .xml and .mxl)
    notes.csv        -> notes.fingering.csv       a table of notes (see formats/table.py)
"""

import argparse
import sys
from pathlib import Path

from .model import HERE, Dedilha

MIDI = (".mid", ".midi")
MUSICXML = (".musicxml", ".xml", ".mxl")
TABLE = (".csv",)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m dedilha",
        description="Piano fingerings for a MIDI file, a MusicXML score or a CSV table of notes.")
    parser.add_argument("file", type=Path, help="MIDI file (.mid, .midi), MusicXML score (.musicxml, .xml, .mxl) "
                                                "or CSV table of notes (.csv)")
    parser.add_argument("-o", "--output", type=Path,
                        help="output file: a CSV table, or for a MusicXML score also a fingered score (default: "
                             "<name>.fingering.csv, or <name>.fingered.musicxml for a MusicXML score)")
    parser.add_argument("--rh-track", type=int, help="MIDI: number of the right-hand track, from 0 (with --lh-track)")
    parser.add_argument("--lh-track", type=int, help="MIDI: number of the left-hand track, from 0 (with --rh-track)")
    parser.add_argument("--rh-part", help="MusicXML: id of the right-hand part, such as P1 (with --lh-part)")
    parser.add_argument("--lh-part", help="MusicXML: id of the left-hand part (with --rh-part)")
    parser.add_argument("--replace", action="store_true", help="MusicXML: replace the fingerings already in the score")
    parser.add_argument("--rule-scale", type=float, help="weight of the ergonomic rules (default 0.3; 0 = network alone)")
    parser.add_argument("--model", type=Path, default=HERE / "model.onnx", help="ONNX model, with config.json beside it")
    args = parser.parse_args()
    if (args.rh_track is None) != (args.lh_track is None):
        parser.error("--rh-track and --lh-track must be given together")
    if (args.rh_part is None) != (args.lh_part is None):
        parser.error("--rh-part and --lh-part must be given together")
    suffix = args.file.suffix.lower()
    if suffix not in MIDI + MUSICXML + TABLE:
        parser.error(f"unknown file type {suffix or '(none)'}: expected {', '.join(MIDI + MUSICXML + TABLE)}")
    if args.output and args.output.suffix.lower() != ".csv" and suffix not in MUSICXML:
        parser.error("only a MusicXML score can be written as a score; other files give a CSV table (-o name.csv)")

    if suffix in MUSICXML:
        musicxml_file(parser, args)
        return
    from .formats import table

    try:
        if suffix in MIDI:
            from .formats import midi

            notes = midi.read(args.file, args.rh_track, args.lh_track)
        else:
            notes = table.read(args.file)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    for note, finger in zip(notes, Dedilha(args.model).fingering(notes, args.rule_scale)):
        note.finger = finger
    out = args.output or args.file.with_suffix(".fingering.csv")
    table.write(notes, out)
    print(f"fingering of {len(notes)} notes written to {out}")


def musicxml_file(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .formats import musicxml, table

    hands = (args.rh_part, args.lh_part) if args.rh_part else None
    try:
        score = musicxml.read(args.file, hands)
    except musicxml.ChooseHands as e:
        parts = ", ".join(f"{i} ({name})" for i, name in e.parts)
        parser.error(f"{e}; the parts are {parts}; name them with --rh-part and --lh-part")
    except musicxml.NotPianoScore as e:
        parser.error(str(e))
    fingers = Dedilha(args.model).fingering(score.notes, args.rule_scale)
    added = musicxml.annotate(score, fingers, args.replace)
    out = args.output or args.file.with_suffix(".fingered.musicxml")
    if out.suffix.lower() == ".csv":
        for note, written, finger in zip(score.notes, score.written, fingers):
            note.finger = written if written and not args.replace else finger
        table.write(score.notes, out)
    else:
        out.write_text(musicxml.to_musicxml(score), encoding="utf-8")
    keys = {musicxml.key_of(n) for n in score.notes}  # a key written twice at once is one note
    kept = 0 if args.replace else len({musicxml.key_of(n) for n, w in zip(score.notes, score.written) if w})
    print(f"fingering of {len(keys)} notes written to {out} ({len(added)} suggested, {kept} kept from the score)")


if __name__ == "__main__":
    sys.exit(main())
