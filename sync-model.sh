#!/bin/sh
# Bring the demo up to date with the model's Hugging Face repository: download dedilha.py,
# config.json and model.onnx into model/ and write the hash of model.onnx into app.js, which
# accepts no other file. Run it after every change to the model repository, check the page and
# the tests, and commit model/ and app.js. Requires the Hugging Face command-line tool
# (pip install huggingface_hub).
set -eu
cd "$(dirname "$0")"
hf download Mapalmeira/dedilha dedilha.py config.json model.onnx --local-dir model
hash=$(sha256sum model/model.onnx | cut -d' ' -f1)
sed -i "s/^const MODEL_SHA256 = \"[0-9a-f]*\";$/const MODEL_SHA256 = \"$hash\";/" app.js
grep -q "^const MODEL_SHA256 = \"$hash\";$" app.js || { echo "could not update MODEL_SHA256 in app.js" >&2; exit 1; }
rm -rf model/.cache
git status --short model app.js
