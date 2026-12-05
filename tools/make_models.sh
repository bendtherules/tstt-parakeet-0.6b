#!/bin/sh
# Build every Tiny-model file (f32, int8, int4) from the extracted .nemo in models/nemo:
#   mkdir -p models/nemo && curl -L https://huggingface.co/nvidia/stt_en_conformer_ctc_small/resolve/main/stt_en_conformer_ctc_small.nemo | tar -x -C models/nemo
# PY=path/to/python overrides the interpreter (default .venv/bin/python; needs numpy, pyyaml, torch).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY tools/convert.py models/nemo models/ctc_small.f32.tstt   --quant f32
$PY tools/convert.py models/nemo models/ctc_small.q8.tstt    --quant q8 --fold-ln
$PY tools/convert.py models/nemo models/ctc_small.q4.tstt    --quant q4 --fold-ln --group 32
$PY tools/convert.py models/nemo models/ctc_small.q4g16.tstt --quant q4 --fold-ln --group 16
# GPTQ int4 needs calibration audio: data/calib.tsv (rows: id<TAB>wav path), e.g. 64 dev-clean + 64 dev-other
# LibriSpeech utterances prepared with tools/prep_librispeech.py. Never calibrate on test data.
if [ -f data/calib.tsv ]; then
    $PY tools/convert.py models/nemo models/ctc_small.q4gptq.tstt --quant q4 --fold-ln --group 32 --gptq data/calib.tsv
else
    echo "skipping ctc_small.q4gptq.tstt: no data/calib.tsv (see the comment in $0)"
fi
