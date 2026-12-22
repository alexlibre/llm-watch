#!/usr/bin/env bash
set -euo pipefail
P="${PREFIX:-$HOME/.local}"; L="${LLAMA_DIR:-$HOME/llama.cpp}"
S="$(cd "$(dirname "$0")" && pwd)"
command -v python3 >/dev/null || { echo "python3 required"; exit 1; }
python3 -c "import curses" 2>/dev/null || { echo "python curses required"; exit 1; }
case "$P$L" in *"|"*|*$'\n'*) echo "bad PREFIX/LLAMA_DIR"; exit 1;; esac
mkdir -p "$P/lib/llm-watch" "$P/bin" "$HOME/.config/systemd/user"
install -m755 "$S/llm_watch.py" "$P/lib/llm-watch/llm_watch.py"
install -m755 "$S/bin/llm-watch" "$P/bin/llm-watch"
if command -v systemctl >/dev/null 2>&1; then
  sed -e "s|@PY@|$P/lib/llm-watch/llm_watch.py|g" -e "s|@LLAMA@|$L|g" \
    "$S/systemd/llm-watch.service.in" > "$HOME/.config/systemd/user/llm-watch.service"
  systemctl --user daemon-reload && systemctl --user enable --now llm-watch.service
else
  echo "no systemd: start daemon manually: llm-watch daemon"
fi
case ":$PATH:" in *":$P/bin:"*) ;; *) echo "export PATH=\"$P/bin:\$PATH\"" >> "$HOME/.bashrc";; esac
echo "installed: llm-watch (source ~/.bashrc if PATH was updated)"
