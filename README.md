# llm-watch

![llm-watch monitor](docs/screenshot.png)

![llm-watch launch](docs/screenshot2.png)

Status: **beta** (v0.1.0b3) — API, keys, and layout may still change.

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
  and MoE cache, KV type, ubatch, threads, sampling, DFlash2 draft);
  command preview;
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

`install.sh` copies `llm_watch.py` and `llm_watchlib/` to `$PREFIX/lib/llm-watch/`,
the wrapper to `$PREFIX/bin/llm-watch`, enables and restarts the user unit
`llm-watch.service`, and adds `$PREFIX/bin` to `PATH` in `~/.bashrc` when needed.

| Variable | Default | Role |
| --- | --- | --- |
| `LLAMA_DIR` | `~/llama.cpp` | llama.cpp tree: logs, models, watch files, server binary |
| `LLM_WATCH_PY` | `~/.local/lib/llm-watch/llm_watch.py` | Module path used by the wrapper |
| `PREFIX` | `~/.local` | Install prefix |

## Quickstart

1. Clone and install:

```bash
git clone https://github.com/alexlibre/llm-watch
cd llm-watch
./install.sh
source ~/.bashrc
```

2. Put a `.gguf` under `$LLAMA_DIR/models/<name>/` (default `~/llama.cpp`).
   `$LLAMA_DIR/logs` and `$LLAMA_DIR/build/bin/llama-server` must exist for Launch.

3. Open the TUI:

```bash
llm-watch
```

4. Press `2` or `Tab` for Launch. Pick the model, check **VRAM estimate**
   against **GPU usable**, then press `L` and confirm.

5. Watch Monitor (`1`) for server uptime, live llama VRAM, and the log.
   After a request the prefill chart title keeps `prefill last`.

```bash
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

The wrapper starts or restarts `llm-watch.service` when the unit is idle or
`state.json` has a different version, waits for `watch/state.json`, then
runs the TUI.

## Keys

- `Tab` / `1` / `2` switch tabs; `?` help; `q` quit.
- Log: `a` follow, `p` pause, `j`/`k`/wheel/arrows/PgUp/PgDn scroll,
  `g`/`G` ends, `f` filter, `F` clear filter. Scrolling up leaves follow;
  scrolling back to the bottom resumes follow.
- Launch: arrows or `j`/`k` move, Left/Right or `-`/`+`/Space edit, Enter
  opens a dialog (model picker, or a value prompt); `L` launch, `S` stop,
  `R` reset, `C` pull running cmdline, `F` fit VRAM, `A` last good, `B` advice, `V` full argv, `E` export, `W` save preset, `O` load next preset.

## Files under LLAMA_DIR

| Path | Role |
| --- | --- |
| `logs/*.log` | Server logs; newest file is followed |
| `watch/state.json` | Daemon snapshot for the TUI |
| `watch/events.jsonl` | Task history for `report` |
| `watch/presets.json` | Launch presets |
| `watch/calib.json` | Per-profile VRAM estimate correction |
| `watch/launches.jsonl` | Launch planned / ok / oom journal |
| `watch/last_good.json` | Last successful loaded profile |
| `watch/launch-command.sh` | Last exported command |
| `drafts/*.gguf` | DFlash2 draft models. Launch looks here, not under `models/`. |
| `models/` | GGUF discovery for Launch |
| `build/bin/llama-server` | Launch binary |

## License

MIT
