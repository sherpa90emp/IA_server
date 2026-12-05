#!/usr/bin/env bash

# IA_server/avvia_jarvis.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVTOP_SCRIPT="$ROOT_DIR/utilities/nvtop.sh"

if command -v gnome-terminal &> /dev/null; then
    gnome-terminal --title="NVTOP Monitor" -- bash "$NVTOP_SCRIPT" &
elif command -v konsole &> /dev/null; then
    konsole -e bash "$NVTOP_SCRIPT" &
elif command -v xfce4-terminal &> /dev/null; then
    xfce4-terminal -e "bash '$NVTOP_SCRIPT'" &
elif command -v xterm &> /dev/null; then
    xterm -e bash "$NVTOP_SCRIPT" &
else
    echo "[WARN] Nessun emulatore di terminale grafico trovato, salto nvtop."
fi

cd "$ROOT_DIR" || exit 1

python main_jarvis.py
