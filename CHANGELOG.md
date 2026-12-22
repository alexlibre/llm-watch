# Changelog

## v0.1.0b3
- Launch can start `llama-server` with DFlash2: `--spec-type draft-dflash2`,
  `-md` from `$LLAMA_DIR/drafts`, `--spec-draft-n-max` 4, `--spec-draft-p-min` 0,
  and the draft on the GPU. The VRAM estimate includes the draft file plus
  buffers. Monitor shows draft acceptance from the server log.

## v0.1.0b2
- Live prefill tok/s now follows the server log or processed/elapsed.
  A one-second `/slots` ubatch jump is no longer drawn as 1024–2062 t/s.

## v0.1.0b1 (first beta)
- Install and the wrapper restart the daemon when the module version changes.
  The daemon writes `version` into `state.json`; the TUI marks a mismatch.
- The run fingerprint stays filled while `llama-server` is alive, including
  after the daemon switches log files. The header shows model, ctx, and
  llama/other VRAM.
- Launch and stop ask for confirmation. Esc leaves the current server alone.
- Stdlib tests cover OOM compact, fit warnings, estimate overflow/tight, and
  log OOM after a successful load.
- Launch compares fields with the running cmdline (`C` pulls it) and shows
  `est vs live`. After a stable load the daemon writes a per-profile VRAM
  calibration.
- Session bar shows `llama-server` uptime. Current request task/phase/tg
  are separate factoids from run averages.
- Launch `F` proposes a lighter VRAM set. `A` applies the last successful
  profile. Each `L` is recorded in `watch/launches.jsonl` and listed by
  `report`.
- Log loads are split with `--- load <file> ---`. Launch shows a short
  command, VRAM fields above sampling, and memory above the live chart.
  `cache_reuse_disabled` is yellow. Prefill keeps the last live rate.
  Bottleneck advice is on Launch (`B`).
- The CLI stays `llm_watch.py`; parse, estimate, daemon, and the TUI live
  in `llm_watchlib`. `install.sh` copies the package next to the entry
  file. Prefill last is taken from the prompt-eval line when the server
  does not print live progress.

## v0.1.0a4
- Launch marks VRAM overflow only when the estimate exceeds usable GPU
  memory. A remaining headroom below 256 MiB is shown as a yellow tight fit.
- The live `llama-server` VRAM is listed next to the estimate.
- `failed to fit params to free device memory` stays a fit warning. It is
  no longer rewritten as OOM when the load can still succeed.

## v0.1.0a3
- CUDA OOM is named in the log, Launch status, and session bar. Crash lines
  are compacted to short `OOM:` text and wrap to the pane width.
- Launch VRAM check uses usable GPU memory: total minus other GPU apps, plus
  a 256 MiB margin. Overflow is marked in red against that budget.
- Defunct `llama-server` processes are ignored and reaped so a load crash
  does not look like a live pid.

## v0.1.0a2
- Header shows a detailed bottleneck (`idle`, `PCIe-upload`, `CPU-experts`,
  `GPU-bound`, `mixed`) with the deciding GPU, CPU, and PCIe numbers, shortened
  so the line still fits.
- Dialogs: model field opens a picker with full GGUF names; value prompts
  scroll horizontally, replace the current value on first keystroke, and
  restore the TUI after close. Help overlay lists the current keys.
- Hotkey legend is spelled out in the footer and repeated on the log pane
  and the Launch pane.
- Log: scrolling up leaves follow; returning to the bottom resumes follow.
  The log pane is slightly wider.
- Charts advance every tick. A missing sample is recorded as `0` instead of
  freezing the series.
- Launch tab estimates VRAM and RAM from the current parameters and GGUF
  tensor sizes. The summary marks VRAM overflow in red.

## v0.1.0a1 (first alpha)
- Monitor tab: bar charts (util / decode tg / prefill / power / SSD read),
  compact realtime log (pause/scroll/filter), totals + factoid grid,
  bottleneck indicator (CPU-experts / PCIe-upload / GPU / idle).
- Launch tab: editable launch params, command preview, presets, export .sh,
  start/stop/restart of llama-server.
- Daemon: 1 s phased pipeline (poll @0.0, render @+0.5), log telemetry +
  nvidia-smi + /proc + /slots + /metrics; flicker-free padded redraw.
- Installer: ~/.local bin+lib + systemd user service; `llm-watch` wrapper.
- Security: pgrep -x exact match, ESC/C0 sanitization, alias sanitize,
  quoted systemd unit.
