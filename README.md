# llm-watch

![llm-watch monitor](docs/screenshot.png)

![llm-watch launch](docs/screenshot2.png)

Status: **alpha** (v0.1.0a4) — API, keys, and layout may change.

htop-like terminal monitor and launch control for a `llama.cpp` server,
tuned for MoE-offload setups (limited VRAM, experts on CPU, dynamic MoE
cache). Stdlib-only Python (`curses`), no third-party packages.

Full reference: **[docs/manual.md](docs/manual.md)**.

## Features

- **Monitor:** bar charts for GPU util, decode tg, prefill, power, and SSD
  read; compact live log with pause, scroll, and filter; IN/OUT totals and
  a factoid grid (decode/prefill t/s, cache hit, context fill, cold/warm,
  graphs reused, reallocs, queue, llama CPU, SSD read, PCIe TX, RAM
  available, IO PSI); detailed bottleneck that still fits the header.
- **Launch:** editable server parameters (ngl, GPU expert layers, `-cmoe`
  and MoE cache, KV type, ubatch, threads, sampling); command preview;
  live VRAM/RAM estimate from the current fields, compared with usable GPU
  memory after other apps, with overflow in red; crash logs wrap and call
  out CUDA OOM; model picker dialog; presets; export `.sh`; start, stop,
  and restart `llama-server`.
- **Daemon:** 1 s sample loop (poll on the second, TUI redraw +0.5 s);
  telemetry from the server log, `nvidia-smi`, `/proc`, `/slots`, and
  `/metrics`; padded redraw.
- **Report:** median cold/warm prefill, decode t/s, and cache-hit percent
  grouped by launch profile.

## Requirements

- Linux with procfs. A systemd user session is the usual way to run the
  daemon. WSL2 covers process and log telemetry; GPU panels need
  `nvidia-smi` in the guest.
- Python ≥ 3.10 with `curses`. No pip dependencies.
- NVIDIA driver and `nvidia-smi` (Arch: `nvidia-utils`) for GPU and PCIe
  panels. Without them those fields show `-`. The CUDA toolkit is only
  needed to build `llama.cpp` with GPU offload.
- `$LLAMA_DIR/build/bin/llama-server` for the Launch tab. Monitor works
  with any already-running `llama-server`.
- Terminal ≥ 100×24. A recent `llama.cpp` for `--lazy-mode`, `--load-mode`,
  `--slots`, and `--metrics`.
- `$LLAMA_DIR` must exist (default `~/llama.cpp`). The process creates
  `$LLAMA_DIR/watch`. Launch writes logs to `$LLAMA_DIR/logs/<alias>.log`.

Without systemd, start the daemon yourself: `llm-watch daemon`.

## Install

```bash
git clone https://github.com/alexlibre/llm-watch
cd llm-watch
./install.sh
source ~/.bashrc
```

`install.sh` copies the module to `$PREFIX/lib/llm-watch/`, the wrapper to
`$PREFIX/bin/llm-watch`, enables the user unit `llm-watch.service`, and
adds `$PREFIX/bin` to `PATH` in `~/.bashrc` when needed.

| Variable | Default | Role |
| --- | --- | --- |
| `LLAMA_DIR` | `~/llama.cpp` | llama.cpp tree: logs, models, watch files, server binary |
| `LLM_WATCH_PY` | `~/.local/lib/llm-watch/llm_watch.py` | Module path used by the wrapper |
| `PREFIX` | `~/.local` | Install prefix |

## Quickstart

```bash
./install.sh && source ~/.bashrc
# Put a .gguf under $LLAMA_DIR/models/<name>/
# Start llama-server on port 8080 with --slots --metrics, or use Launch.
llm-watch
llm-watch report
```

GPU and bus panels are NVIDIA-only. HTTP telemetry is read from
`127.0.0.1:8080`.

## Commands

```text
llm-watch              # TUI
llm-watch tui
llm-watch daemon       # telemetry loop; --poll SECONDS (default 1.0)
llm-watch report
llm-watch --version
```

The wrapper starts `llm-watch.service` when the unit is idle, waits for
`watch/state.json`, then runs the TUI.

## Keys

- `Tab` / `1` / `2` switch tabs; `?` help; `q` quit.
- Log: `a` follow, `p` pause, `j`/`k`/wheel/arrows/PgUp/PgDn scroll,
  `g`/`G` ends, `f` filter, `F` clear filter. Scrolling up leaves follow;
  scrolling back to the bottom resumes follow.
- Launch: arrows or `j`/`k` move, Left/Right or `-`/`+`/Space edit, Enter
  opens a dialog (model picker, or a value prompt); `L` launch, `S` stop,
  `R` reset, `E` export, `W` save preset, `O` load next preset.

## Files under LLAMA_DIR

| Path | Role |
| --- | --- |
| `logs/*.log` | Server logs; newest file is followed |
| `watch/state.json` | Daemon snapshot for the TUI |
| `watch/events.jsonl` | Task history for `report` |
| `watch/presets.json` | Launch presets |
| `watch/launch-command.sh` | Last exported command |
| `models/` | GGUF discovery for Launch |
| `build/bin/llama-server` | Launch binary |

## License

MIT
