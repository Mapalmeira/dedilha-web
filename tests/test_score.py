"""Tests of the page's Python: python/score.py and the MusicXML reader and writer of the
dedilha package it uses (dedilha/formats/musicxml.py). The last one runs the model, with onnxruntime for Python standing in
for onnxruntime-web, and is skipped until ./sync-model.sh has downloaded it.

    ./sync-model.sh
    pip install numpy mido onnxruntime pytest
    pytest tests
"""

import asyncio
import random
import sys
import xml.etree.ElementTree as ET
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

DEMO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DEMO / "python"), str(DEMO)]

import dedilha  # noqa: E402
import score  # noqa: E402
from dedilha.formats import musicxml  # noqa: E402
from dedilha import LEFT, RIGHT, Note  # noqa: E402

MODEL = DEMO / "dedilha" / "model.onnx"


def note(step, octave, duration, staff, finger=None, chord=False, tie=None, alter=None, lyric=False):
    return (
        "<note>"
        + ("<chord/>" if chord else "")
        + f"<pitch><step>{step}</step>"
        + (f"<alter>{alter}</alter>" if alter else "")
        + f"<octave>{octave}</octave></pitch><duration>{duration}</duration>"
        + (f'<tie type="{tie}"/>' if tie else "")
        + f"<staff>{staff}</staff>"
        + (f"<notations><technical><fingering>{finger}</fingering></technical></notations>" if finger else "")
        + ("<lyric><text>la</text></lyric>" if lyric else "")
        + "</note>"
    )


SCORE = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><staves>2</staves></attributes>
      <direction><sound tempo="60"/></direction>
      {note("C", 4, 2, 1, finger=1)}
      {note("E", 4, 2, 1, finger=3, chord=True)}
      {note("D", 4, 2, 1, finger="2-1")}
      {note("F", 4, 4, 1, tie="start", alter=1, lyric=True)}
      <backup><duration>8</duration></backup>
      {note("C", 3, 8, 2, finger=5)}
    </measure>
    <measure number="2">
      {note("F", 4, 2, 1, tie="stop", alter=1)}
      <direction><sound tempo="120"/></direction>
      {note("G", 4, 2, 1, finger="p")}
    </measure>
  </part>
</score-partwise>"""


def mxl(xml: str) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("score.xml", xml)
    return buffer.getvalue()


def test_reads_hands_chords_ties_tempo_and_written_fingers():
    s = musicxml.read(mxl(SCORE))
    got = [(n.hand, n.pitch, n.onset, n.offset, w) for n, w in zip(s.notes, s.written)]
    assert got == [
        (LEFT, 48, 0.0, 4.0, 5),  # whole note in the lower staff, after <backup>
        (RIGHT, 60, 0.0, 1.0, 1),
        (RIGHT, 64, 0.0, 1.0, 3),  # chord note
        (RIGHT, 62, 1.0, 2.0, 2),  # substitution 2-1: the striking finger
        (RIGHT, 66, 2.0, 5.0, 0),  # F# tied across the bar line: one note
        (RIGHT, 67, 5.0, 5.5, 0),  # after the tempo doubles; "p" is not a finger
    ]
    assert s.elements[4].find("tie").get("type") == "start"  # the first note of the tie


def test_asks_for_the_hands_without_a_piano_part():
    with pytest.raises(musicxml.ChooseHands) as e:
        musicxml.read(SCORE.replace("<staves>2</staves>", "").encode())
    assert e.value.parts == [("P1", "Piano")]
    with pytest.raises(musicxml.NotPianoScore):
        musicxml.read(b"not xml")


ONE_STAFF_PARTS = """<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Piano, upper</part-name></score-part>
    <score-part id="P2"><part-name>Piano, lower</part-name></score-part>
  </part-list>
  <part id="P1"><measure number="1"><attributes><divisions>1</divisions></attributes>{}</measure></part>
  <part id="P2"><measure number="1"><attributes><divisions>1</divisions></attributes>{}</measure></part>
</score-partwise>""".format(note("E", 4, 1, 1) + note("G", 4, 1, 1), note("C", 3, 2, 1))


def test_reads_the_piano_written_as_two_one_staff_parts():
    s = musicxml.read(ONE_STAFF_PARTS.encode())
    assert [(n.hand, n.pitch, n.onset) for n in s.notes] == [(LEFT, 48, 0.0), (RIGHT, 64, 0.0), (RIGHT, 67, 0.5)]
    swapped = musicxml.read(ONE_STAFF_PARTS.encode(), hands=("P2", "P1"))
    assert [n.hand for n in swapped.notes] == [RIGHT, LEFT, LEFT]
    renamed = ONE_STAFF_PARTS.replace("Piano, upper", "Violin")
    with pytest.raises(musicxml.ChooseHands) as e:
        musicxml.read(renamed.encode())
    assert e.value.parts == [("P1", "Violin"), ("P2", "Piano, lower")]
    assert len(musicxml.read(renamed.encode(), hands=("P1", "P2")).notes) == 3


def test_annotate_keeps_written_fingers_and_follows_the_schema_order():
    s = musicxml.read(SCORE.encode())
    assert musicxml.annotate(s, [4, 2, 4, 3, 2, 5]) == [4, 5]  # only the two notes without a finger
    tied_head = s.elements[4]
    assert [c.tag for c in tied_head] == ["pitch", "duration", "tie", "staff", "notations", "lyric"]
    assert tied_head.find("notations/technical/fingering").get("placement") == "above"

    again = musicxml.read(musicxml.to_musicxml(s).encode())
    assert again.written == [5, 1, 3, 2, 2, 5]
    assert musicxml.to_musicxml(s).splitlines()[1].startswith("<!DOCTYPE score-partwise")


def test_annotate_replace_overwrites_written_fingers():
    s = musicxml.read(SCORE.encode())
    assert musicxml.annotate(s, [4, 2, 4, 3, 2, 5], replace=True) == [0, 1, 2, 3, 4, 5]
    assert s.elements[0].find(".//fingering").get("placement") == "below"  # left hand
    again = musicxml.read(musicxml.to_musicxml(s).encode())
    assert again.written == [4, 2, 4, 3, 2, 5]
    assert all(len(el.findall(".//fingering")) == 1 for el in again.elements)


TWO_VOICES = f"""<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1"><measure number="1">
    <attributes><divisions>1</divisions><staves>2</staves></attributes>
    {note("G", 4, 2, 1)}
    <backup><duration>2</duration></backup>
    {note("G", 4, 1, 1)}
    {note("E", 4, 1, 1)}
    <backup><duration>2</duration></backup>
    {note("C", 3, 2, 2)}
  </measure></part>
</score-partwise>"""


def test_annotate_marks_a_key_struck_by_two_voices_once():
    s = musicxml.read(TWO_VOICES.encode())
    assert [(n.pitch, n.onset) for n in s.notes] == [(48, 0.0), (67, 0.0), (67, 0.0), (64, 0.5)]
    assert musicxml.annotate(s, [5, 4, 4, 2]) == [0, 1, 3]  # the melody G and the figure's G: one mark
    again = musicxml.read(musicxml.to_musicxml(s).encode())
    assert again.written == [5, 4, 0, 2]

    assert musicxml.annotate(again, [5, 3, 3, 1], replace=True) == [0, 1, 3]
    assert [len(el.findall(".//fingering")) for el in again.elements] == [1, 1, 0, 1]

    written = "<duration>1</duration><staff>1</staff><notations><technical><fingering>3</fingering></technical></notations>"
    s = musicxml.read(TWO_VOICES.replace("<duration>1</duration><staff>1</staff>", written, 1).encode())
    assert s.written == [0, 0, 3, 0]  # the figure's G has a written finger, so its key is fingered
    assert musicxml.annotate(s, [5, 4, 4, 2]) == [0, 3]


def test_process_counts_a_key_struck_by_two_voices_once():
    config = {"features": dedilha.FEATURES, "window": 256, "stride": 128, "rule_scale": 0.3}

    async def network(x):  # any network will do: only the counts are checked
        return np.full((len(x), 5), 0.2, dtype=np.float32)

    result = asyncio.run(score.process(TWO_VOICES.encode(), network, config))
    assert (result["notes"], result["suggested"], result["kept"]) == (3, 3, 0)  # 4 notes, 3 keys

    written = "<duration>1</duration><staff>1</staff><notations><technical><fingering>3</fingering></technical></notations>"
    both = TWO_VOICES.replace("<duration>2</duration><staff>1</staff>", written.replace(">1<", ">2<", 1), 1)
    both = both.replace("<duration>1</duration><staff>1</staff>", written, 1)  # both voices' G4 fingered
    result = asyncio.run(score.process(both.encode(), network, config))
    assert (result["notes"], result["suggested"], result["kept"]) == (3, 2, 1)


def test_merge_repeated_joins_a_key_struck_twice_at_once():
    notes = [Note(0.0, 1.0, 67, RIGHT), Note(0.0, 0.25, 67, RIGHT), Note(0.0, 1.0, 67, LEFT), Note(0.5, 2.0, 67, RIGHT)]
    notes[1].offset = 1.5  # the shorter-starting voice may also be the one held longer
    merged, where = dedilha.merge_repeated(notes)
    assert where == [0, 0, 1, 2]  # same key and moment in one hand only
    assert [(m.onset, m.offset, m.hand) for m in merged] == [(0.0, 1.5, RIGHT), (0.0, 1.0, LEFT), (0.5, 2.0, RIGHT)]
    assert notes[0].offset == 1.0  # the input notes are left unchanged


def test_parse_fingering():
    cases = [("3", 3), (" 4 ", 4), ("3-1", 3), ("5–4", 5), ("6", 0), ("p", 0), ("", 0), ("12", 0)]
    assert [musicxml.parse_fingering(text) for text, _ in cases] == [finger for _, finger in cases]


def long_score(measures: int = 80) -> bytes:
    """A two-staff piano score with eighth notes in both hands, wandering by steps and leaps
    through C major, long enough for several network windows per hand. The first note of every
    fourth measure has a written finger."""
    rng = random.Random(0)
    white = [p for p in range(36, 85) if p % 12 in (0, 2, 4, 5, 7, 9, 11)]
    ranges = {1: (white.index(60), white.index(84)), 2: (white.index(36), white.index(60))}
    position = {1: white.index(72), 2: white.index(48)}
    measure_xml = []
    for m in range(measures):
        notes = ["<attributes><divisions>2</divisions><staves>2</staves></attributes>" if m == 0 else ""]
        for staff in (1, 2):
            if staff == 2:
                notes.append("<backup><duration>8</duration></backup>")
            for i in range(8):
                low, high = ranges[staff]
                position[staff] = min(max(position[staff] + rng.choice((-2, -1, -1, 1, 1, 2)), low), high)
                pitch = white[position[staff]]
                step = "C D EF G A B"[pitch % 12]
                notes.append(note(step, pitch // 12 - 1, 1, staff, finger=3 if m % 4 == 0 and i == 0 else None))
        measure_xml.append(f'<measure number="{m + 1}">{"".join(notes)}</measure>')
    return f"""<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">{"".join(measure_xml)}</part>
</score-partwise>""".encode()


@pytest.mark.skipif(not MODEL.exists(), reason="model not downloaded; run ./sync-model.sh")
def test_suggest_matches_the_inference_script():
    model = dedilha.Dedilha(MODEL)
    config = {"features": dedilha.FEATURES, "window": model.window, "stride": model.stride, "rule_scale": model.rule_scale}

    async def network(x):
        return model.session.run(None, {"features": x[None]})[0][0]

    data = long_score()
    s = musicxml.read(data)
    assert sum(n.hand == LEFT for n in s.notes) > 2 * model.window  # several windows per hand
    assert asyncio.run(score.suggest(s.notes, network, config)) == model.fingering(s.notes)

    # a second voice on the same keys changes nothing: its notes get the fingers of their keys
    doubled = s.notes + [Note(n.onset, n.onset + 0.05, n.pitch, n.hand) for n in s.notes[::7]]
    fingers = model.fingering(doubled)
    assert fingers[: len(s.notes)] == model.fingering(s.notes)
    assert fingers[len(s.notes) :] == fingers[: len(s.notes) : 7]
    assert asyncio.run(score.suggest(doubled, network, config)) == fingers

    result = asyncio.run(score.process(data, network, config))
    assert result["kept"] == sum(map(bool, s.written)) > 0
    assert result["suggested"] + result["kept"] <= result["notes"] == len(s.notes)
    assert result["display"].count(f'id="{score.SUGGESTED_ID}') == result["suggested"] > 0
    assert score.SUGGESTED_ID not in result["download"]
    marks = ET.fromstring(result["download"].encode()).findall(".//fingering")
    assert len(marks) >= result["suggested"]
