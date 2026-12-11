#!/usr/bin/env bash
# Start the Personal Knowledge System. Safe to run repeatedly; works offline after the first run.
set -euo pipefail
cd "$(dirname "$0")"

VENV_DIR="venv"
STAMP="$VENV_DIR/.requirements.sha256"

info() { echo -e "\e[1;34m[*] $*\e[0m"; }
warn() { echo -e "\e[1;33m[!] $*\e[0m"; }
fail() { echo -e "\e[1;31m[x] $*\e[0m"; exit 1; }

command -v python3 >/dev/null || fail "python3 (3.11+) is not installed. Install it with your package manager."

if [ ! -d "$VENV_DIR" ]; then
    info "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# Only reinstall when requirements.txt changed, so normal starts need no network
REQ_HASH="$(python -c 'import hashlib; print(hashlib.sha256(open("requirements.txt", "rb").read()).hexdigest())')"
if [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" != "$REQ_HASH" ]; then
    info "Installing dependencies..."
    pip install --quiet --upgrade pip
    pip install --quiet -r requirements.txt
    echo "$REQ_HASH" > "$STAMP"
fi

MODEL="$(python -c 'from app.config import get_settings; print(get_settings().llm_model)')"
OLLAMA_URL="$(python -c 'from app.config import get_settings; print(get_settings().ollama_url)')"
if ! curl -sf "$OLLAMA_URL/api/tags" >/dev/null; then
    warn "Ollama is not running at $OLLAMA_URL. Start it with: systemctl start ollama"
elif ! curl -sf "$OLLAMA_URL/api/tags" | python -c "import json,sys; m='$MODEL'; names={x['name'] for x in json.load(sys.stdin)['models']}; sys.exit(0 if m in names or m+':latest' in names else 1)"; then
    warn "Model '$MODEL' is not installed. Run: ollama pull $MODEL"
fi

exec python run.py
