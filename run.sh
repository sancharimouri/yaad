#!/bin/sh
# Start the Yaad hub (Ollama must be running: `ollama serve` or the system service).
# Phones use https on 8443 (browsers only allow the microphone on https); the wearable uses http on 8000.
cd "$(dirname "$0")"
export YAAD_HOME="${YAAD_HOME:-$HOME/yaad-home}" YAAD_MODELS="${YAAD_MODELS:-$HOME/.cache/yaad}"
mkdir -p "$YAAD_HOME"
[ -s "$YAAD_HOME/key" ] || (umask 077; .venv/bin/python -c "import secrets; print(secrets.token_urlsafe(16))" > "$YAAD_HOME/key")
IP=$(hostname -I 2>/dev/null | cut -d' ' -f1)
# the hub's own certificate (made once, offline); phones show a warning the first time, then remember it
[ -s "$YAAD_HOME/cert.pem" ] || (umask 077; openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -subj "/CN=yaad" \
  -addext "subjectAltName=IP:${IP:-127.0.0.1},IP:127.0.0.1" -keyout "$YAAD_HOME/cert.key" -out "$YAAD_HOME/cert.pem" 2>/dev/null) \
  || echo "!! openssl missing: phones get http only, where the microphone is blocked."
if [ -s "$YAAD_HOME/cert.pem" ]; then
  echo "Family phones: open https://$IP:8443/?key=$(cat "$YAAD_HOME/key") once (tap Advanced > Proceed on the warning)."
else
  echo "Family phones: open http://$IP:8000/?key=$(cat "$YAAD_HOME/key") once."
fi
echo "Wearable: put the same key in firmware/main/config.h (HUB_KEY); it uses http://$IP:8000."
exec .venv/bin/python -m yaad.server
