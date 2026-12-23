#!/bin/sh
# Start the Yaad hub (Ollama must be running: `ollama serve` or the system service).
cd "$(dirname "$0")"
export YAAD_HOME="${YAAD_HOME:-$HOME/yaad-home}" YAAD_MODELS="${YAAD_MODELS:-$HOME/.cache/yaad}"
mkdir -p "$YAAD_HOME"
[ -s "$YAAD_HOME/key" ] || (umask 077; .venv/bin/python -c "import secrets; print(secrets.token_urlsafe(16))" > "$YAAD_HOME/key")
echo "Family phones: open http://$(hostname -I 2>/dev/null | cut -d' ' -f1):8000/?key=$(cat "$YAAD_HOME/key") once."
echo "Wearable: put the same key in firmware/main/config.h (HUB_KEY)."
exec .venv/bin/uvicorn yaad.server:app --host 0.0.0.0 --port 8000
