# Dedilha web demo

**[Open the demo](https://mapalmeira.github.io/dedilha-web/)** · [Model on Hugging Face](https://huggingface.co/Mapalmeira/dedilha)

A web page that suggests piano fingerings for MusicXML scores with [Dedilha](https://huggingface.co/Mapalmeira/dedilha). Open a score (`.musicxml`, `.xml` or `.mxl`), and the page writes a finger above each right-hand note and below each left-hand note. The fingered score can be downloaded as MusicXML or printed, which also saves it as a PDF. Everything runs in the browser, and the score is never uploaded.

Fingerings already written in the score are kept unless "Replace fingerings already in the score" is checked. Suggested fingers appear in orange and kept ones in black. When the score has no piano part with two staves, the page asks which part each hand plays.

## Running it locally

```bash
python3 -m http.server 8000
```

Then open <http://localhost:8000>; opening `index.html` directly from the disk does not work.

## How it works

[Pyodide](https://pyodide.org) runs Python in the browser: `dedilha/`, a copy of the model's Python package, reads the score, computes the features, decodes the fingering and writes it into the score, and `python/score.py` connects it to the page. The network runs in [ONNX Runtime Web](https://onnxruntime.ai), and [Verovio](https://www.verovio.org) engraves the score. These libraries are loaded from the jsDelivr CDN in the versions pinned at the top of `app.js`, about 60 MB on the first visit together with the model.

The page executes only code from this repository and those libraries. The network, `model.onnx`, is downloaded from Hugging Face and used only if its SHA-256 matches the hash recorded in `app.js`, so the page rejects any file other than the published model.

## Tests

```bash
./sync-model.sh
pip install numpy onnxruntime pytest
pytest tests
```

The test that compares the page's fingering with the model's own needs the network, which `./sync-model.sh` downloads into `dedilha/`; without it, that test is skipped.

## Licence

The code is released under the MIT licence; see [LICENSE](LICENSE). The model weights are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); see the [model card](https://huggingface.co/Mapalmeira/dedilha).
