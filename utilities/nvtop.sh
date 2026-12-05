#!/usr/bin/env bash

# IA_server/utilities/nvtop.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -x "$SCRIPT_DIR/../../nvtop/build/src/nvtop" ]; then
    cd "$SCRIPT_DIR/../../nvtop/build" && ./src/nvtop
elif command -v nvtop &> /dev/null; then
    nvtop
else
    echo "[ERRORE] Eseguibile nvtop non trovato in $SCRIPT_DIR/../../nvtop/build/src/nvtop"
    read -p "Premi INVIO per chiudere..."
fi
