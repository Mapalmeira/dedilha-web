# Copyright (c) 2026 Matheus Palmeira Leite Rocha
# SPDX-License-Identifier: MIT

"""Bridge between the page (app.js) and score.py, run in Pyodide.

It converts the JavaScript values the page passes in and wraps the page's network function,
which runs the model in onnxruntime-web, as the async network that score.suggest expects.
"""

import numpy as np

import score
from dedilha.formats import musicxml


async def process(data, run_network, config, replace, right_part, left_part):
    """data: Uint8Array with the file; run_network: async JS function from a flat int64 array of
    features (n * 8) to a Float32Array of probabilities (n * 5); config: the parsed config.json;
    right_part, left_part: part ids chosen for each hand, or null to find the piano part.

    Returns score.process's dict, or {"error": message}, with "parts": [[id, name], ...] when
    the page must ask for the part of each hand."""

    async def network(x: np.ndarray) -> np.ndarray:
        # run_network copies the array before its first await: Pyodide releases it on return
        out = await run_network(np.ascontiguousarray(x, dtype=np.int64).ravel())
        return np.frombuffer(out.to_bytes(), dtype=np.float32).reshape(len(x), 5)

    hands = (str(right_part), str(left_part)) if right_part and left_part else None
    try:
        return await score.process(data.to_bytes(), network, config.to_py(), bool(replace), hands)
    except musicxml.ChooseHands as e:
        return {"error": str(e), "parts": [list(p) for p in e.parts]}
    except musicxml.NotPianoScore as e:
        return {"error": str(e)}
