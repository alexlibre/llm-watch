# Changelog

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
