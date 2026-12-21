#!/bin/sh
# Bring the demo up to date with the model's Hugging Face repository: download the dedilha
# package, config.json and model.onnx into dedilha/ and write the hash of model.onnx into
# app.js, which accepts no other file. Run it after every change to the model repository, check
# the page and the tests, and commit dedilha/ and app.js. Requires the Hugging Face command-line tool
# (pip install huggingface_hub).
set -eu
cd "$(dirname "$0")"
hf download Mapalmeira/dedilha __init__.py __main__.py model.py formats/__init__.py formats/table.py \
  formats/midi.py formats/musicxml.py config.json model.onnx --local-dir dedilha
hash=$(sha256sum dedilha/model.onnx | cut -d' ' -f1)
sed -i "s/^const MODEL_SHA256 = \"[0-9a-f]*\";$/const MODEL_SHA256 = \"$hash\";/" app.js
grep -q "^const MODEL_SHA256 = \"$hash\";$" app.js || { echo "could not update MODEL_SHA256 in app.js" >&2; exit 1; }
rm -rf dedilha/.cache
git status --short dedilha app.js
