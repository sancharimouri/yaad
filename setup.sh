#!/bin/sh
# One-command hub setup for the laptop: Python deps, Ollama + Gemma 3n E4B, every model pre-downloaded,
# so Yaad works offline afterwards.  Usage: ./setup.sh   then   ./run.sh
# Speech recognition (IndicConformer ONNX, ~400 MB) comes from the Kaggle export job; needs the kaggle CLI logged
# in as the account that ran it (sancharimouri), or copy asr_bn/ and asr_hi/ into $YAAD_MODELS by hand.
set -e
cd "$(dirname "$0")"
export YAAD_MODELS="${YAAD_MODELS:-$HOME/.cache/yaad}"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || uv venv -q -p 3.12 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt
.venv/bin/python -c "import torch, transformers, onnxruntime; print('torch', torch.__version__, '| transformers', transformers.__version__, '| onnxruntime', onnxruntime.__version__)"

if ! command -v ollama >/dev/null; then
  # Ollama's installer unpacks a .tar.zst
  command -v zstd >/dev/null || { command -v dnf >/dev/null && sudo dnf install -y zstd; } || sudo apt-get install -y zstd
  curl -fsSL https://ollama.com/install.sh | sh
fi
(ollama list >/dev/null 2>&1) || (ollama serve >/dev/null 2>&1 &) ; sleep 5
ollama pull "${YAAD_LLM:-gemma3n:e4b}"

mkdir -p "$YAAD_MODELS"
if [ ! -f "$YAAD_MODELS/asr_bn/model_config.json" ]; then
  if command -v kaggle >/dev/null; then
    kaggle kernels output sancharimouri/yaad-asr-export -p "$YAAD_MODELS" -o
  else
    echo "!! Speech models missing: copy asr_bn/ and asr_hi/ into $YAAD_MODELS (Kaggle job yaad-asr-export output)."
  fi
fi

# fetch every other model once while online (faces, objects, voice ID, TTS, VAD, text vectors)
.venv/bin/python - <<'PY'
from yaad.perception import Faces, Objects, Speech, TextEmbed
import numpy as np
f = Faces(); f.det; f.rec
o = Objects(); o.model(["spectacles"]); o.free
s = Speech(); s.vad; s.ecapa
for lang in ("bn", "hi"):
    s.say("নমস্কার" if lang == "bn" else "नमस्ते", lang)
TextEmbed()("hello")
print("all models ready")
PY
echo "Done. Start the hub with ./run.sh, then open http://<this laptop's IP>:8000 on the phone."
