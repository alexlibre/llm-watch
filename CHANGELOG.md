# Changelog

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
