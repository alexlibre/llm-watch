# llm-watch manual

Version **0.1.0b3** (beta). Layout, keys, and flags may still change.

llm-watch is a terminal monitor and launch controller for a `llama.cpp`
`llama-server` process. It is built for MoE offload on machines with limited
VRAM: some expert layers stay on the GPU, the rest run on the CPU, and an
optional dynamic MoE cache keeps hot experts in VRAM.

The program is a CLI entry `llm_watch.py` plus the stdlib package
`llm_watchlib` (`curses`, `urllib`, `json`, `subprocess`). A background daemon
collects telemetry once per second. The TUI reads that snapshot and draws
Monitor and Launch. A separate `report` command summarises completed tasks.

![Monitor tab](screenshot.png)

## Contents

1. [Requirements](#requirements)
2. [Install](#install)
3. [Directory layout](#directory-layout)
4. [Environment](#environment)
5. [CLI](#cli)
6. [Daemon](#daemon)
7. [Monitor tab](#monitor-tab)
8. [Launch tab](#launch-tab)
9. [Keys](#keys)
10. [Report](#report)
11. [Metrics](#metrics)
12. [Bottleneck and alerts](#bottleneck-and-alerts)
13. [Log view](#log-view)
14. [systemd](#systemd)
15. [Security](#security)

## Requirements

- Linux with procfs. A systemd user session is the default way to keep the
  daemon running.
- WSL2 works for process and log telemetry. GPU and PCIe panels need
  `nvidia-smi` inside the guest.
- Python 3.10 or newer, with the `curses` module.
- Terminal size at least **100×24**. Below that the TUI shows
  `terminal too small (need >=100x24)`.
- NVIDIA driver and `nvidia-smi` (on Arch: `nvidia-utils`) for GPU, power,
  temperature, VRAM, and PCIe throughput. Without them those fields show `-`.
  llm-watch itself does not need the CUDA toolkit. CUDA is only required to
  build `llama.cpp` with GPU offload.
- `$LLAMA_DIR/build/bin/llama-server` for the Launch tab. Monitor attaches to
  any `llama-server` that is already running.
- A recent `llama.cpp` build that understands `--lazy-mode`, `--load-mode`,
  `--slots`, `--metrics`, and `--spec-type draft-dflash2`. Launch always
  passes the first four. DFlash2 flags are added when `speculative` is
  `dflash2`.

`$LLAMA_DIR` must exist before the first run. On import the module creates
`$LLAMA_DIR/watch`.

## Install

From a clone of the repository:

```bash
git clone https://github.com/alexlibre/llm-watch
cd llm-watch
./install.sh
source ~/.bashrc
llm-watch
```

`install.sh` does the following:

1. Checks that `python3` and `curses` are available.
2. Copies `llm_watch.py` and `llm_watchlib/` to `$PREFIX/lib/llm-watch/`.
3. Copies the wrapper to `$PREFIX/bin/llm-watch`.
4. Writes `~/.config/systemd/user/llm-watch.service` from
   `systemd/llm-watch.service.in`, substituting the installed Python path and
   `LLAMA_DIR`.
5. Runs `systemctl --user daemon-reload`,
   `systemctl --user enable llm-watch.service`, and
   `systemctl --user restart llm-watch.service`.
6. Appends `$PREFIX/bin` to `PATH` in `~/.bashrc` when that directory is not
   already on `PATH`.

`PREFIX` defaults to `$HOME/.local`. `LLAMA_DIR` defaults to `$HOME/llama.cpp`
and is baked into the unit file at install time.

If `systemctl` is missing, the installer prints
`no systemd: start daemon manually: llm-watch daemon`.

The wrapper `llm-watch`:

1. Resolves the Python module from `LLM_WATCH_PY`, then
   `$HOME/.local/lib/llm-watch/llm_watch.py`, then
   `$LLAMA_DIR/tools/llm_watch.py`.
2. Starts `llm-watch.service` when systemd is present and the unit is idle.
   Restarts the unit when `state.json` is missing or its `version` differs
   from the TUI module.
3. Waits up to three seconds for `$LLAMA_DIR/watch/state.json`.
4. Runs `python3` with `tui` when no command is given, otherwise forwards the
   arguments.

### Quick start

1. `./install.sh` and `source ~/.bashrc` if `PATH` was updated.
2. Place a GGUF under `$LLAMA_DIR/models/<name>/` (or
   `$LLAMA_DIR/models/<group>/<name>/`). `$LLAMA_DIR/logs` and
   `build/bin/llama-server` are required for Launch.
3. Run `llm-watch`. Press `2` for Launch, check estimate against usable
   VRAM, press `L`, and confirm.
4. Press `1` for Monitor: server uptime, live llama VRAM, and the log.
   After a request the prefill chart title keeps `prefill last`.

A server started outside Launch should listen on port 8080 with `--slots`
and `--metrics`. Then:

```bash
llm-watch
llm-watch report
```

Example server line:

```bash
llama-server -m /path/model.gguf --port 8080 -ngl 99 --ctx-size 8192 --slots --metrics
```

## Directory layout

Paths are relative to `LLAMA_DIR` (default `~/llama.cpp`).

| Path | Role |
| --- | --- |
| `logs/*.log` | Server logs. The daemon and the TUI follow the newest file by mtime. |
| `watch/state.json` | Latest telemetry snapshot for the TUI. Written atomically via `state.tmp`. |
| `watch/events.jsonl` | Task, load, and alert events. Input for `report`. |
| `watch/presets.json` | Named Launch presets. |
| `watch/calib.json` | Per-profile VRAM estimate correction. |
| `watch/launches.jsonl` | Planned, successful, and OOM Launch records. |
| `watch/last_good.json` | Last profile that stayed loaded long enough to calibrate. |
| `watch/launch-command.sh` | Command exported with `E` on the Launch tab. |
| `models/*/*.gguf` and `models/*/*/*.gguf` | Models offered on the Launch tab. Split files other than `00001-of-00002.gguf` are skipped. Names containing `dflash` are skipped. |
| `drafts/*.gguf` | DFlash2 draft GGUFs. Default file: `drafts/dflash2-Qwen4-35B-A3B-Q8_0.gguf`. |
| `build/bin/llama-server` | Binary used by Launch. |

Launch writes `--log-file` to `logs/<alias>.log`. The `logs` directory must
already exist.

## Environment

| Variable | Used by | Default | Meaning |
| --- | --- | --- | --- |
| `LLAMA_DIR` | module, wrapper, installer | `$HOME/llama.cpp` | Root of logs, models, watch files, and `llama-server`. |
| `LLM_WATCH_PY` | wrapper | `$HOME/.local/lib/llm-watch/llm_watch.py` | Path to `llm_watch.py`. |
| `PREFIX` | installer | `$HOME/.local` | Install prefix for `bin/` and `lib/`. |

The systemd unit sets `LLAMA_DIR` to the value used when `install.sh` ran.

## CLI

```text
llm-watch [--version] [--poll SECONDS] {daemon,tui,report}
```

| Invocation | Effect |
| --- | --- |
| `llm-watch` or `llm-watch tui` | Curses interface. |
| `llm-watch daemon` | Telemetry loop. `--poll` sets the sample interval in seconds (default `1.0`). |
| `llm-watch report` | Print a profile table from `events.jsonl`. |
| `llm-watch --version` | Print `llm-watch 0.1.0b3`. |

The TUI needs a running daemon (or a fresh `state.json`) for charts, GPU
numbers, and the session bar. The log pane reads `logs/` directly.

## Daemon

`llm-watch daemon` tails the newest `logs/*.log`, starting about 300 KB from
the end. On first pass it rebuilds in-memory stats from that tail and does
not append those events to `events.jsonl`. Later lines that parse as events
are appended.

Source lives in `llm_watch.py` (CLI) and `llm_watchlib/` (paths, log parse,
telemetry, GGUF, estimate, launch, daemon, report, TUI). Install copies both.

Every `--poll` seconds the daemon:

1. Finds a live `llama-server` with `pgrep -x llama-server`, skipping
   defunct PIDs.
2. Fingerprints `/proc/<pid>/cmdline` on every poll: alias, model path,
   `-cmoe`, `--moe-cache-mib`, GPU expert layers, `exps=CPU`, ngl, ctx,
   ubatch, batch, parallel, KV types, flash-attn, load/lazy, cache-reuse,
   and port. Switching the followed log file keeps the current fingerprint.
   After a stable load the daemon writes `watch/calib.json` for that
   profile.
3. Samples `nvidia-smi` for temperature, SM clock, power, utilisation, VRAM,
   throttle reasons, pstate, and PCIe link. Samples `nvidia-smi dmon -s t`
   for PCIe RX/TX.
4. Reads `/proc/<pid>/stat`, `status`, and `io` for CPU percent, RSS, thread
   count, uptime, and SSD read/write MB/s. Reads `/proc/meminfo`,
   `/proc/loadavg`, and `/proc/pressure/{io,memory}`.
5. GETs `http://127.0.0.1:8080/slots` and `http://127.0.0.1:8080/metrics`.
6. Updates ring buffers of length 240 for decode tg, prefill, watts, GPU
   util, temperature, VRAM, CPU, SSD read, and PCIe TX. A missing sample is
   stored as `0`, so every series advances on each poll.
7. Writes `state.json`, including the daemon `version`.

When the server PID changes, decode/prefill stats, rings, and the
similarity window are reset.

Log parsing recognises prompt progress, prompt eval, decode eval, live
`n_gen` / `tg`, LCP slot similarity, LRU slot selection, graphs reused,
graph reallocs, model load, `n_ctx_slot`, slot release, and
`cache_reuse is not supported`.

A completed task is recorded when an `eval time` line arrives. Prefill
numbers come from the matching prompt-eval line for the same task id.
`f_sim` is the last LCP similarity, or `0.0` after LRU selection. A task is
**cold** when `f_sim` is present and below `0.5`.

HTTP polling always uses port **8080**. Launch may start the server on
another port; Monitor HTTP fields then stay empty until a server listens on
8080.

## Monitor tab

Header:

- Clock, version, tab hints, tick and render offset.
- Version line: TUI version. If the daemon `version` differs, the line
  adds `daemon vX mismatch`.
- Run line: alias, model file, pid, `cmoe`, cache MiB, GPU expert layers,
  context, KV type, ubatch. A live pid with an empty fingerprint shows
  `run: unknown`.
- Live line: VRAM used/total, llama and other GPU MiB, decode `tg` and
  3-second `tg`, power, temperature, GPU util, cache hit percent, and a
  detailed bottleneck
  (`idle`, `PCIe-upload`, `CPU-experts`, `GPU-bound`, or `mixed`) with the
  GPU, CPU, and PCIe numbers that selected it. The line is shortened when
  the terminal is narrow so the bottleneck still fits.

Left pane, top row: bar charts for GPU util, decode tg, and live prefill
tok/s. After prefill ends, the chart title keeps `prefill last N t/s`.

Left pane, bottom row: Power (green-to-red ramp on 256-colour terminals),
SSD read MB/s, and **TOTALS / FACTOIDS**.

Totals show **IN** and **OUT** token counts. The factoid grid is two columns
when the pane is wide enough, otherwise one column. Labels keep a gap so
they do not run together. On a short terminal each factoid is one line.

| Label | Source |
| --- | --- |
| `req task` | Current request task id |
| `req phase` | `prefill`, `decode`, or `idle` |
| `req tg t/s` | Live decode tok/s of the current request |
| `req in/out` | Prompt and generated tokens of the current request |
| `dec t/s mean` | Mean decode tok/s over completed tasks in this run |
| `pre cold t/s` | Mean prefill tok/s for cold tasks |
| `pre warm t/s` | Mean prefill tok/s for warm tasks |
| `cache hit` | Share of the last 50 tasks with `f_sim >= 0.9` |
| `ctx fill` | Context used / context size, percent |
| `cold/warm` | Cold and warm task counts |
| `graphs reused` | Last `graphs reused` value from the log |
| `reallocs` | Last graph realloc count |
| `queue` | Slots or metrics `requests_processing` |
| `llama CPU` | `llama-server` CPU percent |
| `SSD r MB/s` | Process `read_bytes` rate |
| `PCIe tx MB/s` | `nvidia-smi dmon` TX |
| `RAM avail MiB` | `MemAvailable` |
| `PSI io` | IO pressure `some avg10` |

Right pane: compacted live log. Title shows file name, visible line count,
and mode `FOLLOW`, `PAUSED`, or `SCROLL`. Long lines wrap to the pane
width. CUDA `out of memory` lines become short `OOM:` text. After a load
crash the log title, Launch status, and session bar name the OOM.

Session bar: `llama-server` uptime, TUI uptime, session IN/OUT from the
daemon stats, cold/warm counts, decode `n` / mean / min / max, and the
alert list. An OOM crash is shown at the start of the bar in red.

Charts keep up to 240 samples. Bars are one column wide with a one-column
gap. The vertical scale is the min and max of the visible series. Empty
charts show `(no data yet)`. Each tick appends a new point; if the daemon
has no reading, the point is `0` and the chart keeps moving.

The TUI redraws the header, charts, and session bar once per second, half a
second after the daemon sample (`tick=1s off=0.5s`). Each line is padded
with spaces so the previous frame does not show through. The footer shows
the hotkeys for the current tab.

## Launch tab

![Launch tab](screenshot2.png)

Left pane **PARAMS**: VRAM/RAM fields first, then a `SAMPLING` header.
The model row shows the file name. On a tall terminal a short VRAM legend
sits under the fields.

Right pane **COMMAND / STATUS / LIVE / MEMORY**: a short command line
(model, gpuExp, ctx, ubatch, kv, ngl, spec), status, pid, the memory estimate,
other GPU processes, live decode tg, bottleneck advice, a short decode
chart, and IN/OUT. `V` expands the full argv.

Defaults (before a running server fingerprint is applied):

| Field | Default |
| --- | --- |
| model | first discovered GGUF |
| alias | parent directory of the model path, two levels up |
| n-gpu-layers | 99 |
| gpu expert layers | 6 |
| exps=CPU | on |
| -cmoe | off |
| moe-cache-mib | 1200 |
| moe-cache-cpu-share | 0.5 |
| ctx-size | 86016 |
| cache-type-k / v | `q8_0` |
| batch-size | 2048 |
| ubatch-size | 1024 |
| threads | 8 |
| threads-batch | 16 |
| parallel | 1 |
| flash-attn | on |
| load-mode | mmap |
| lazy-mode | on |
| cache-reuse | 256 |
| speculative | `dflash2` when the default draft file exists, else `off` |
| draft model | `$LLAMA_DIR/drafts/dflash2-Qwen4-35B-A3B-Q8_0.gguf` |
| spec-draft-n-max | 4 |
| spec-draft-p-min | 0.0 |
| n predict | 16384 |
| temp | 0.7 |
| top-p | 0.95 |
| top-k | 20 |
| min-p | 0.0 |
| port | 8080 |
| host | `127.0.0.1` |

When a `llama-server` is already running, the form starts from that
cmdline. `C` pulls the running cmdline again. Reset (`R`) copies ctx, ubatch,
cache MiB, KV type, GPU expert layers, `-cmoe`, `exps=CPU`, alias, and
DFlash2 fields from that process.

When `speculative` is `dflash2`, Launch adds `-md`, `--spec-type draft-dflash2`,
`--spec-draft-n-max`, `--spec-draft-p-min`, and `--spec-draft-ngl 99`. A missing
draft file stops the launch. The VRAM table adds a `draft` row for the file
plus 128 MiB of buffers. Names with `dflash` are left out of the model picker.

### Field ranges

| Field | Kind | Step | Min | Max |
| --- | --- | --- | --- | --- |
| n-gpu-layers | int | 1 | 1 | 99 |
| gpu expert layers | int | 1 | 0 | 48 |
| moe-cache-mib | int | 100 | 0 | 8000 |
| moe-cache-cpu-share | float | 0.1 | 0.0 | 1.0 |
| ctx-size | int | 4096 | 2048 | 131072 |
| cache-type-k / v | select | | `f16`, `q8_0`, `q4_0` | |
| batch-size | int | 256 | 256 | 8192 |
| ubatch-size | int | 256 | 128 | 8192 |
| threads / threads-batch | int | 1 | 1 | 32 |
| parallel | int | 1 | 1 | 8 |
| flash-attn | select | | `on`, `off`, `auto` | |
| load-mode | select | | `mmap`, `none` | |
| cache-reuse | int | 64 | 0 | 4096 |
| speculative | select | | `off`, `dflash2` | |
| draft model | str | | path to a DFlash2 GGUF | |
| spec-draft-n-max | int | 1 | 1 | 16 |
| spec-draft-p-min | float | 0.05 | 0.0 | 1.0 |
| n predict | int | 1024 | 256 | 65536 |
| temp | float | 0.05 | 0.0 | 2.0 |
| top-p | float | 0.05 | 0.0 | 1.0 |
| top-k | int | 1 | 0 | 100 |
| min-p | float | 0.05 | 0.0 | 1.0 |
| port | int | 1 | 1024 | 65535 |

Turning `-cmoe` on turns `exps=CPU` off. Turning `exps=CPU` on turns `-cmoe`
off.

Enter on the model field opens a picker of discovered GGUFs with the full
file name. `e` in that picker switches to a path prompt. Enter on an
integer, float, or string field opens a one-line prompt. The current value
is highlighted; the first typed character replaces it. Arrows move the
cursor, and long values scroll horizontally. Escape cancels the dialog.
Left/right on the model field cycles discovered GGUFs and sets alias from
the path. After a dialog closes, the TUI redraws.

### Memory estimate

The Launch pane recomputes an approximate memory table whenever a parameter
changes. Tensor sizes come from the GGUF header (split shards included).
GPU weights follow `n-gpu-layers`, GPU expert layers, `exps=CPU`, `-cmoe`,
and the always-on `per_layer_token_embd=CPU` override. KV cache scales with
context size, `parallel`, KV type, and the number of layers that store K/V.
Indexer and SSM state, MoE cache MiB, and a compute/CUDA allowance are
added separately.

The summary shows estimated VRAM, estimate versus live llama VRAM, the
calibration delta, other GPU apps, usable GPU memory (capacity minus those
apps), current GPU use, live llama VRAM, and headroom. After a stable load
the daemon stores `live - raw estimate` in `watch/calib.json` for that
profile and later estimates apply the delta. Overflow is true when the
estimate exceeds usable GPU memory. Launch status shows `params match` or
`params differ` against the running cmdline.
Those rows and a `VRAM OVERFLOW` line are drawn in red. If the estimate
still fits but headroom is below 256 MiB, the headroom row and a
`VRAM TIGHT` line are drawn in yellow. RAM rows show mapped or resident
weights versus `MemAvailable`. The numbers are a planning estimate, not a
substitute for a real load. After a load crash the status line reports
`OOM:` and the CUDA allocation that failed.

### Generated command

Launch always passes `--jinja`, `--cache-prompt`, `--slots`, `--metrics`,
and `--log-file logs/<alias>.log`. Host is `127.0.0.1`.

Tensor override (`-ot`) is always present:

- If gpu expert layers is *N* > 0, layers `0 .. N-1` match
  `blk.(0|1|...|N-1).ffn_.*exps=CUDA0`.
- If `exps=CPU` is on, `exps=CPU` is appended.
- `per_layer_token_embd=CPU` is always appended.

If `-cmoe` is on, the command also gets `-cmoe`, `--moe-cache-mib`, and
`--moe-cache-cpu-share`.

`L` stops any running `llama-server`, sanitises alias to
`[A-Za-z0-9._-]` (max 64 characters), appends stdout and stderr to the alias
log, and starts the new process in its own session with cwd `LLAMA_DIR`.
`S` sends `SIGTERM`, waits up to six seconds, then `SIGKILL` if the process
is still alive.

`E` writes an executable `watch/launch-command.sh`. `W` stores the current
parameter dict under a name in `presets.json`. `O` cycles presets in sorted
name order.

## Keys

### Global

| Key | Action |
| --- | --- |
| `Tab` | Switch Monitor and Launch |
| `1` | Monitor |
| `2` | Launch |
| `?` | Help overlay. Any key closes it |
| `q` / `Q` | Quit |

### Monitor log

| Key | Action |
| --- | --- |
| `a` | Follow the live tail |
| `p` | Pause or resume |
| `j` / Down | Scroll one line toward older text and leave follow |
| `k` / Up | Scroll one line toward newer text |
| Mouse wheel | Scroll three lines |
| Page Down / Page Up | Scroll one pane |
| `g` | Jump to the oldest line |
| `G` | Jump to the newest line and resume follow unless paused |
| `f` | Filter by substring |
| `F` | Clear the filter |

Scrolling up leaves follow and freezes a snapshot. Scrolling back to the
newest line, or pressing `G`, resumes follow unless the log is paused.
The log pane footer repeats `a follow  p pause  j/k scroll  g/G  f/F`.

### Launch

| Key | Action |
| --- | --- |
| Up / `k`, Down / `j` | Move the selected field |
| Left / `-` | Decrease a number, previous select option, previous model |
| Right / `+` / Space | Increase a number, next select option, next model, toggle a bool |
| Enter | Open the model picker or a value dialog; toggle a bool; cycle a select |
| `L` | Launch or restart after confirm when a pid is live or VRAM overflow is marked |
| `S` | Stop after confirm |
| `R` | Reset to defaults, overlaying the running server fingerprint |
| `C` | Pull the running server cmdline into the Launch fields |
| `F` | Propose a lighter VRAM set. Enter applies, Esc cancels. Does not start the server |
| `A` | Apply the last good profile, or fit if none is stored. Does not start the server |
| `B` | Apply the bottleneck advice when it changes parameters. Does not start the server |
| `V` | Expand or collapse the full `llama-server` argv |
| `E` | Export `launch-command.sh` |
| `W` | Save preset |
| `O` | Load next preset |

## Report

`llm-watch report` reads `watch/events.jsonl`, keeps `type=task` records,
and groups them by alias, `cmoe`, cache MiB, GPU expert layers, ubatch, and
KV type.

Columns:

```text
profile  cmoe  cacheMiB  gpuExp  ub  kv  n  coldTPS  warmTPS  decTPS  hit%
```

`coldTPS`, `warmTPS`, and `decTPS` are medians. `hit%` is the share of tasks
in the group with `f_sim >= 0.9`. Missing medians print as `-`.

If `watch/launches.jsonl` has records, `report` then prints a launch table:
model, gpuExp, ctx, ubatch, estimate, live MiB, and outcome `planned` /
`ok` / `oom`.

## Metrics

| Name | Meaning |
| --- | --- |
| `tg` | Instant decode tokens per second from the live `n_gen` log line, or from `/metrics` predicted tokens while a slot is decoding |
| `tg_3s` | Three-second decode rate from the same line |
| prefill live | Tokens per second from the latest prompt-progress log line, otherwise processed tokens divided by elapsed prefill time |
| prefill last | Rate from the completed `prompt eval time` line; the chart title keeps this after the request |
| cache hit | Last 50 completed tasks, fraction with LCP `f_sim >= 0.9` |
| ctx fill | `ctx_used / ctx`. `ctx` comes from `n_ctx_slot` or `--ctx-size` |
| IN | `llamacpp:prompt_tokens_total` when `/metrics` is available, otherwise the sum of prefill tokens from completed tasks |
| OUT | `llamacpp:predicted_tokens_total` or `llamacpp:tokens_predicted_total` when `/metrics` is available, otherwise the sum of decode tokens |
| live prefill rate | Prompt-progress log line from `llama-server`, otherwise `n_prompt_tokens_processed` divided by elapsed prefill time. A one-second slot or `/metrics` jump is not used |
| cold / warm | Cold: LCP similarity below 0.5. Warm: every other completed task, including LRU selections (`f_sim = 0`) |
| GPU util, power, temp, VRAM | First GPU reported by `nvidia-smi` |
| PCIe tx | Last numeric fields of `nvidia-smi dmon -s t` |
| llama CPU | Delta of utime+stime over the poll interval, times 100 |
| SSD read | Delta of `/proc/<pid>/io` `read_bytes`, MB/s |
| RAM avail | `MemAvailable` in MiB |
| PSI io / memory | `some avg10` from `/proc/pressure` |
| queue | Count of `/slots` entries with `is_processing`, overridden by `llamacpp:requests_processing` when `/metrics` parses |

Decode histogram buckets: 0–10, 10–20, 20–30, 30–40, 40–50, 50+. Prefill
buckets: 0–100, 100–200, 200–300, 300–400, 400–500, 500+. Similarity
histogram: `< 0.5`, `0.5–0.9`, `>= 0.9`.

## Bottleneck and alerts

Bottleneck is evaluated in this order:

1. `idle` — GPU util `< 5` and llama CPU `< 5`. Header example:
   `idle: GPU 0% CPU 0%`
2. `PCIe-upload` — PCIe TX `> 400`. Header example:
   `PCIe-upload: tx 420 MB/s`
3. `CPU-experts` — llama CPU `> 80` and GPU util `< 60`. Header example:
   `CPU-experts: CPU 92% GPU 41%`
4. `GPU` — GPU util `> 80`. Header example: `GPU-bound: util 91%`
5. `mixed` — none of the above. Header example:
   `mixed: GPU 35% CPU 40% tx 80 MB/s`

The daemon stores both the short tag and the detailed line in
`state.json`. The TUI prints the detailed line and drops extra live fields
when the terminal is too narrow for the full header.

Alerts written into `state.json`:

| Alert | Condition |
| --- | --- |
| `gpu_hot` | GPU temperature `>= 80` °C |
| `throttle:<reasons>` | `clocks_event_reasons.active` is outside `{0x0, 0x0000000000000000, 0x400, 0x0000000000000400}` |
| `cache_reuse_disabled` | The log contained `cache_reuse is not supported` |
| `cuda_oom` | The log reported CUDA out of memory and `llama-server` is not running |

The session bar uses a red foreground for OOM, `gpu_hot`, and throttle.
`cache_reuse_disabled` alone paints the bar yellow.

A log line `graph reallocs = A / B` with `B > 0` is stored as event
`vram_realloc_changed`.

## Log view

The TUI log reader tails the newest `*.log`, keeps 4000 compacted lines,
wraps each line to the pane width, and starts from the last 200 KB when it
opens a file. A `loading model` line inserts `--- load <basename> ---`
above the compacted load text.

Compaction:

- Drop a leading `HH:MM:SS.mmm` timestamp.
- Rewrite `slot … id N | task T |` as `[T]`.
- `prompt processing …` → `pre <n> <pct>% <t>s <tps>t/s`
- `n_gen … tg … tg_3s` → `gen <n> tg <tg>/<tg_3s>`
- prompt eval → `PRE <tok>tok <s>s <tps>t/s`
- decode eval → `DEC <tok>tok <s>s <tps>t/s`
- total time → `total <s>s <tok>tok`
- graphs / reallocs / LCP / LRU / stop / task start shortened similarly.
- CUDA malloc / buffer alloc / KV cache failures → `E OOM: …`
- `failed to fit params to free device memory` → `W fit: params exceed free device memory`

Lines `model has unused tensor … -- ignoring` collapse into
`... N unused tensors ignored`.

Colours: `W` yellow, `E` red, `D` blue, `I` green, compacted `gen`/`pre`/
`PRE`/`DEC` cyan.

ANSI CSI/OSC sequences and C0 control bytes are stripped before display.
The same strip runs in the daemon before parsing.

## systemd

User unit `llm-watch.service`:

- `ExecStart=/usr/bin/python3 <installed llm_watch.py> daemon`
- `Restart=on-failure`, `RestartSec=2`
- `Environment="LLAMA_DIR=…"`
- `WantedBy=default.target`

Useful commands:

```bash
systemctl --user status llm-watch.service
systemctl --user restart llm-watch.service
journalctl --user -u llm-watch.service
```

The wrapper starts the unit if it is not active. Stopping the TUI leaves the
daemon running.

## Security

- Server discovery uses `pgrep -x llama-server` (exact process name).
- Log text is sanitised: ANSI escapes and C0 controls become spaces before
  curses output.
- Launch alias is reduced to `[A-Za-z0-9._-]` and capped at 64 characters.
- The generated unit quotes `ExecStart` and `LLAMA_DIR`.
- The installer rejects `PREFIX` or `LLAMA_DIR` values that contain `|` or a
  newline.

## License

MIT. See [LICENSE](../LICENSE).
