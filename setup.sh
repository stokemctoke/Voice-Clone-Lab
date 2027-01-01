#!/bin/bash
# Voice Clone Lab: install and start it on your own or a rented GPU. The Hugging Face Space doesn't use this.
#
#   ./setup.sh                 install if needed, then start
#   ./setup.sh install         install or repair the packages (safe to run again)
#   ./setup.sh start [opts]    start it; options go to scripts/launch.py, such as --port 7861 or --password secret
#   ./setup.sh update          get the latest code from GitHub and update the packages
#   ./setup.sh info            show the address and login details again
#   ./setup.sh help            list the start options
#
# On a rented machine (one with /workspace) it listens for outside connections and always asks for a password.
# Set VOICE_LAB_PASSWORD to choose it; otherwise one is made up and kept in password.txt.
# Models go in /workspace/models (or models/ here), logs in /workspace/logs (or logs/ here).
set -eo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"
VENV="$HERE/venv"

if [ -d /workspace ]; then LOGS=/workspace/logs; RENTED=1; else LOGS="$HERE/logs"; RENTED=0; fi
mkdir -p "$LOGS"
MODE="${1:-auto}"
[ $# -gt 0 ] && shift
LOG="$LOGS/voice-clone-lab_${MODE}_$(date +%Y%m%d-%H%M%S).log"

install() {
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null; then
    echo "Installing uv, which manages Python for Voice Clone Lab..."
    if command -v curl >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh
    else wget -qO- https://astral.sh/uv/install.sh | sh; fi
  fi
  if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then
    for tool in ffmpeg sox; do
      command -v $tool >/dev/null || MISSING="$MISSING $tool"
    done
    if [ -n "$MISSING" ]; then
      echo "Installing$MISSING..."
      apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $MISSING
    fi
  fi
  [ -d "$VENV" ] || uv venv --python 3.12 "$VENV"
  "$VENV/bin/python" scripts/install_packages.py
  echo
  echo "Voice Clone Lab is installed. Start it with: ./setup.sh start"
}

start() {
  [ -f "$VENV/.installed" ] || install
  local extra=()
  [ "$RENTED" = 1 ] && extra+=(--listen)
  exec "$VENV/bin/python" scripts/launch.py "${extra[@]}" "$@"
}

case "$MODE" in
  auto)    { [ -f "$VENV/.installed" ] || install; } 2>&1 | tee "$LOG"; start "$@" 2>&1 | tee -a "$LOG" ;;
  install) install 2>&1 | tee "$LOG" ;;
  start)   start "$@" 2>&1 | tee "$LOG" ;;
  update)  { git pull --ff-only && install; } 2>&1 | tee "$LOG" ;;
  info)    extra=(); [ "$RENTED" = 1 ] && extra+=(--listen); "$VENV/bin/python" scripts/launch.py "${extra[@]}" --info "$@"; exit ;;
  help|-h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; echo; "$VENV/bin/python" scripts/launch.py --help 2>/dev/null || true; exit ;;
  *) echo "Unknown mode '$MODE'. Use install, start, update, info or help."; exit 1 ;;
esac
