# Copyright (c) 2026 Matheus Palmeira Leite Rocha
# SPDX-License-Identifier: MIT

"""The page's use of the dedilha package, run in Pyodide.

suggest   chooses a finger for every note as dedilha.Dedilha.fingering does, but with the
          network supplied by the caller, since in the browser it runs in onnxruntime-web and
          returns its result asynchronously;
process   reads a MusicXML score with dedilha.formats.musicxml, fingers it and returns the
          annotated score, for download and for display.
"""

import numpy as np

from dedilha import model
from dedilha.formats import musicxml
from dedilha.model import LEFT, RIGHT, Note

SUGGESTED_ID = "dedilha-suggested-"  # id prefix of the notes fingered by Dedilha, in `display`


async def suggest(notes: list[Note], network, config: dict, rule_scale: float | None = None) -> list[int]:
    """One finger per note, as dedilha.Dedilha.fingering computes it, but with the network given
    as `network`: an async function from one window of features (n, 8) to probabilities (n, 5).
    config holds the settings of config.json."""
    if config["features"] != model.FEATURES:
        raise ValueError(f"unexpected features {config['features']}")
    merged, where = model.merge_repeated(notes)
    fingers = await _suggest(merged, network, config, rule_scale)
    return [fingers[j] for j in where]


async def _suggest(notes: list[Note], network, config: dict, rule_scale: float | None) -> list[int]:
    scale = config["rule_scale"] if rule_scale is None else rule_scale
    position = {id(n): i for i, n in enumerate(notes)}
    costs = np.zeros((len(notes), 6))
    for hand in (RIGHT, LEFT):
        ordered, x = model.encode_hand(notes, hand)
        if ordered:
            probs = await _probabilities(x, network, config["window"], config["stride"])
            costs[[position[id(n)] for n in ordered], 1:] = -np.log(np.maximum(probs, 1e-6))
    if scale == 0:
        return [int(f) for f in costs[:, 1:].argmin(1) + 1]
    return model.decode(notes, costs, scale)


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


async def process(data: bytes, network, config: dict, replace: bool = False,
                  hands: tuple[str, str] | None = None) -> dict:
    """Read a MusicXML or .mxl file, finger it and return the annotated score twice: `download`,
    and `display`, in which the notes that received a suggested finger have ids starting with
    SUGGESTED_ID, so that the page can tell those fingers from the ones already in the score
    (Verovio ignores the colour of a fingering mark but keeps the id of its note).
    hands: as in musicxml.read."""
    score = musicxml.read(data, hands)
    if not score.notes:
        raise musicxml.NotPianoScore("the piano part has no notes")
    fingers = await suggest(score.notes, network, config)
    added = musicxml.annotate(score, fingers, replace)
    download = musicxml.to_musicxml(score)
    for i in added:
        score.elements[i].set("id", f"{SUGGESTED_ID}{i}")
    # counted in keys struck, like the marks: a key written twice at once is one note
    return {
        "display": musicxml.to_musicxml(score),
        "download": download,
        "notes": len({musicxml.key_of(n) for n in score.notes}),
        "suggested": len(added),
        "kept": len({musicxml.key_of(n) for n, w in zip(score.notes, score.written) if w}) if not replace else 0,
    }
