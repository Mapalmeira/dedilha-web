# Copyright (c) 2026 Matheus Palmeira Leite Rocha
# SPDX-License-Identifier: MIT

"""MusicXML in and out for the Dedilha web demo.

read_score   reads the piano part of a MusicXML file into dedilha.Note objects, keeping the
             <note> element each one came from;
suggest      chooses a finger for every note, with the network supplied by the caller, since in
             the browser it runs in onnxruntime-web and returns its result asynchronously;
annotate     writes the fingers into the score as <fingering> marks;
process      does all three and serialises the annotated score.

The reader follows the one used to extract fingerings from PDMX for training
(pianofinger/musicxml.py in the training code): the piano part is the part with two staves,
the upper staff is the right hand and the lower the left, grace and cue notes are skipped,
repeats are not expanded and tied notes are merged into one note, which receives one finger.
Some scores write the piano as two parts of one staff each instead; the caller can then name
the part of each hand, and two such parts called "piano" or left unnamed are taken as the
right hand and the left, in that order.
"""

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from io import BytesIO

import numpy as np

import dedilha
from dedilha import LEFT, RIGHT, Note

_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# "3", or a substitution such as "3-1" / "3–1" / "3 1" (the finger that strikes is kept)
_FINGER = re.compile(r"^\s*([1-5])(?:\s*[-–~ ]\s*[1-5])?\s*$")
DEFAULT_TEMPO = 120.0  # quarter notes per minute, when the score has no tempo mark
SUGGESTED_ID = "dedilha-suggested-"  # id prefix of the notes fingered by Dedilha, in `display`
# children of <note> that MusicXML places after <notations>
_AFTER_NOTATIONS = ("lyric", "play", "listen")


class NotPianoScore(ValueError):
    pass


class ChooseHands(NotPianoScore):
    """The score has no two-staff piano part, so the caller must say which part each hand plays."""

    def __init__(self, parts: list[tuple[str, str]]):
        super().__init__("no piano part with two staves: choose the part of each hand")
        self.parts = parts  # (id, name) of every part


@dataclass
class Score:
    root: ET.Element
    doctype: str  # the source's <!DOCTYPE ...>, or ""
    notes: list[Note]  # sorted by onset, then pitch
    elements: list[ET.Element]  # the <note> of each note (the first of a tied chain)
    written: list[int]  # the finger already marked on each note in the score; 0 = none


# ------------------------------------------------------------------------------ reading


def xml_bytes(data: bytes) -> bytes:
    """The score document of a MusicXML file, uncompressing a .mxl archive."""
    if not data.startswith(b"PK\x03\x04"):
        return data
    with zipfile.ZipFile(BytesIO(data)) as z:
        names = z.namelist()
        root = None
        if "META-INF/container.xml" in names:
            rootfile = ET.fromstring(z.read("META-INF/container.xml")).find(".//rootfile")
            if rootfile is not None:
                root = rootfile.get("full-path")
        if root is None:
            root = next((n for n in names if n.endswith((".xml", ".musicxml")) and not n.startswith("META-INF")), None)
        if root is None:
            raise NotPianoScore("the .mxl archive contains no MusicXML document")
        return z.read(root)


def parse_fingering(text: str | None) -> int:
    m = _FINGER.match(text or "")
    return int(m.group(1)) if m else 0


def _pitch(note: ET.Element) -> int | None:
    p = note.find("pitch")
    if p is None:
        return None
    alter = p.findtext("alter")
    return 12 * (int(p.findtext("octave")) + 1) + _STEP[p.findtext("step")] + round(float(alter or 0))


def _written_finger(note: ET.Element) -> int:
    for f in note.iter("fingering"):
        if f.get("substitution") != "yes" and (finger := parse_fingering(f.text)):
            return finger
    return 0


def read_score(data: bytes, hands: tuple[str, str] | None = None) -> Score:
    """The notes of a MusicXML or .mxl file's piano part, or of the two parts given in `hands`
    as the ids of the right-hand part and the left-hand part."""
    data = xml_bytes(data)
    try:
        root = ET.fromstring(data)
    except ET.ParseError as e:
        raise NotPianoScore(f"not a readable MusicXML file ({e})") from None
    if root.tag != "score-partwise":
        raise NotPianoScore(f"unsupported MusicXML document <{root.tag}>; expected <score-partwise>")
    parts = {p.get("id"): p for p in root.findall("part")}
    names = {sp.get("id"): " ".join((sp.findtext("part-name") or "").split()) for sp in root.iter("score-part")}
    if hands is None:
        hands = _piano_parts(parts, names)
    if not set(hands) <= set(parts):
        raise NotPianoScore(f"no part with id {next(h for h in hands if h not in parts)}")

    tempos: list[tuple[float, float]] = []  # (time in quarters, quarters per minute)
    raw: list[list] = []  # [onset_q, offset_q, pitch, hand, element]
    if hands[0] == hands[1]:
        _read_part(parts[hands[0]], lambda staff: {1: RIGHT, 2: LEFT}.get(staff), raw, tempos)
    else:
        _read_part(parts[hands[0]], lambda staff: RIGHT, raw, tempos)
        _read_part(parts[hands[1]], lambda staff: LEFT, raw, tempos)

    seconds = _seconds_converter(tempos)
    kept = [r for r in raw if 0 <= r[2] < 128 and r[1] > r[0]]
    kept.sort(key=lambda r: (r[0], r[2]))
    return Score(
        root=root,
        doctype=_doctype(data),
        notes=[Note(seconds(on), seconds(off), p, hand) for on, off, p, hand, _ in kept],
        elements=[r[4] for r in kept],
        written=[_written_finger(r[4]) for r in kept],
    )


def _piano_parts(parts: dict[str, ET.Element], names: dict[str, str]) -> tuple[str, str]:
    """(right, left) part ids: the two-staff part twice, or two one-staff piano parts."""
    two_staves = [i for i, p in parts.items() if any((s.text or "").strip() == "2" for s in p.iter("staves"))]
    if len(two_staves) == 1:
        return two_staves[0], two_staves[0]
    if not two_staves and len(parts) == 2:
        if all(names.get(i, "") == "" or "piano" in names[i].lower() for i in parts):
            right, left = parts
            return right, left
    raise ChooseHands([(i, names.get(i) or i) for i in parts])


def _read_part(part: ET.Element, hand_of_staff, raw: list[list], tempos: list[tuple[float, float]]) -> None:
    """Append the notes of one part to `raw`, with the hand that hand_of_staff gives each staff
    number (None: skip the staff), and its tempo marks to `tempos`."""
    open_ties: dict[tuple[int, str], list] = {}
    divisions, measure_start = 1.0, 0.0
    for measure in part.findall("measure"):
        t = longest = last_onset = 0.0
        for el in measure:
            if el.tag == "attributes":
                divisions = float(el.findtext("divisions") or divisions)
            elif el.tag in ("direction", "sound"):
                for sound in [el] if el.tag == "sound" else el.iter("sound"):
                    try:
                        tempos.append((measure_start + t, float(sound.get("tempo"))))
                    except (TypeError, ValueError):
                        pass
            elif el.tag == "backup":
                t -= float(el.findtext("duration") or 0) / divisions
            elif el.tag == "forward":
                t += float(el.findtext("duration") or 0) / divisions
                longest = max(longest, t)
            elif el.tag == "note":
                if el.find("grace") is not None:
                    continue
                dur = float(el.findtext("duration") or 0) / divisions
                if el.find("chord") is not None:
                    onset = last_onset
                else:
                    onset, last_onset = t, t
                    t += dur
                    longest = max(longest, t)
                pitch = _pitch(el)
                hand = hand_of_staff(int(el.findtext("staff") or 1))
                if pitch is None or hand is None or el.find("cue") is not None:
                    continue
                ties = {tie.get("type") for tie in el.findall("tie")}
                key = (pitch, hand)
                start, end = measure_start + onset, measure_start + onset + dur
                if "stop" in ties and key in open_ties:
                    note = open_ties.pop(key)
                    note[1] = end
                else:
                    note = [start, end, pitch, hand, el]
                    raw.append(note)
                if "start" in ties:
                    open_ties[key] = note
        measure_start += longest


def _seconds_converter(tempos: list[tuple[float, float]]):
    """Map a time in quarter notes to seconds, following the tempo marks."""
    changes = sorted((q, bpm) for q, bpm in tempos if bpm > 0)
    if not changes or changes[0][0] > 0:
        changes.insert(0, (0.0, DEFAULT_TEMPO))
    starts = [0.0]  # seconds elapsed at each tempo change
    for (q0, bpm0), (q1, _) in zip(changes, changes[1:]):
        starts.append(starts[-1] + (q1 - q0) * 60.0 / bpm0)

    def convert(q: float) -> float:
        i = len(changes) - 1
        while i > 0 and changes[i][0] > q:
            i -= 1
        return starts[i] + (q - changes[i][0]) * 60.0 / changes[i][1]

    return convert


def _doctype(data: bytes) -> str:
    m = re.search(rb"<!DOCTYPE[^>]*>", data[:4096])
    return m.group(0).decode("utf-8", "replace") if m else ""


# ------------------------------------------------------------------------------ fingering


async def suggest(notes: list[Note], network, config: dict, rule_scale: float | None = None) -> list[int]:
    """One finger per note, as dedilha.Dedilha.fingering computes it, but with the network given
    as `network`: an async function from one window of features (n, 8) to probabilities (n, 5).
    config holds the settings of config.json."""
    if config["features"] != dedilha.FEATURES:
        raise ValueError(f"unexpected features {config['features']}")
    merged, where = dedilha.merge_repeated(notes)
    fingers = await _suggest(merged, network, config, rule_scale)
    return [fingers[j] for j in where]


async def _suggest(notes: list[Note], network, config: dict, rule_scale: float | None) -> list[int]:
    scale = config["rule_scale"] if rule_scale is None else rule_scale
    position = {id(n): i for i, n in enumerate(notes)}
    costs = np.zeros((len(notes), 6))
    for hand in (RIGHT, LEFT):
        ordered, x = dedilha.encode_hand(notes, hand)
        if ordered:
            probs = await _probabilities(x, network, config["window"], config["stride"])
            costs[[position[id(n)] for n in ordered], 1:] = -np.log(np.maximum(probs, 1e-6))
    if scale == 0:
        return [int(f) for f in costs[:, 1:].argmin(1) + 1]
    return dedilha.decode(notes, costs, scale)


async def _probabilities(x: np.ndarray, network, window: int, stride: int) -> np.ndarray:
    """dedilha.Dedilha.probabilities with an async network: overlapping windows, averaged."""
    n = len(x)
    starts = list(range(0, max(n - window, 0) + 1, stride))
    if starts[-1] + window < n:
        starts.append(n - window)
    probs, counts = np.zeros((n, 5)), np.zeros((n, 1))
    for s in starts:
        e = min(s + window, n)
        probs[s:e] += await network(x[s:e])
        counts[s:e] += 1
    return probs / counts


# ------------------------------------------------------------------------------ writing


def annotate(score: Score, fingers: list[int], replace: bool = False) -> list[int]:
    """Add a <fingering> mark with each suggested finger to the score, above the notes of the
    right hand and below those of the left. Notes that already carry a finger keep it unless
    `replace`, which removes every fingering mark on them first. A key struck by two voices at
    once, such as a melody note that also begins an accompaniment figure, appears as two notes
    with the same finger; the mark goes on the first only. Returns the indices of the notes that
    received a suggested finger."""
    added = []
    shown = set() if replace else {_key(n) for n, w in zip(score.notes, score.written) if w}
    for i, (note, el, written, finger) in enumerate(zip(score.notes, score.elements, score.written, fingers)):
        if finger == 0 or (written and not replace):
            continue
        for technical in el.iter("technical"):
            for mark in technical.findall("fingering"):
                technical.remove(mark)
        if _key(note) in shown:
            continue
        shown.add(_key(note))
        mark = ET.SubElement(_technical(el), "fingering", placement="above" if note.hand == RIGHT else "below")
        mark.text = str(finger)
        added.append(i)
    return added


def _key(note: Note) -> tuple:
    """The key a note strikes and when: two notes with the same one are a single key press."""
    return note.hand, note.pitch, round(note.onset, 6)


def _technical(note: ET.Element) -> ET.Element:
    """The <technical> element of a <note>, created where the MusicXML schema puts it."""
    notations = note.find("notations")
    if notations is None:
        notations = ET.Element("notations")
        children = list(note)
        position = next((i for i, c in enumerate(children) if c.tag in _AFTER_NOTATIONS), len(children))
        note.insert(position, notations)
    technical = notations.find("technical")
    if technical is None:
        technical = ET.SubElement(notations, "technical")
    return technical


def to_musicxml(score: Score) -> str:
    header = '<?xml version="1.0" encoding="UTF-8"?>\n' + (score.doctype + "\n" if score.doctype else "")
    return header + ET.tostring(score.root, encoding="unicode") + "\n"


async def process(data: bytes, network, config: dict, replace: bool = False,
                  hands: tuple[str, str] | None = None) -> dict:
    """Read a MusicXML or .mxl file, finger it and return the annotated score twice: `download`,
    and `display`, in which the notes that received a suggested finger have ids starting with
    SUGGESTED_ID, so that the page can tell those fingers from the ones already in the score
    (Verovio ignores the colour of a fingering mark but keeps the id of its note).
    hands: as in read_score."""
    score = read_score(data, hands)
    if not score.notes:
        raise NotPianoScore("the piano part has no notes")
    fingers = await suggest(score.notes, network, config)
    added = annotate(score, fingers, replace)
    download = to_musicxml(score)
    for i in added:
        score.elements[i].set("id", f"{SUGGESTED_ID}{i}")
    # counted in keys struck, like the marks: a key written twice at once is one note
    return {
        "display": to_musicxml(score),
        "download": download,
        "notes": len({_key(n) for n in score.notes}),
        "suggested": len(added),
        "kept": len({_key(n) for n, w in zip(score.notes, score.written) if w}) if not replace else 0,
    }
