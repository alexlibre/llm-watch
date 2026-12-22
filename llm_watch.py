#!/usr/bin/env python3
"""llm-watch: htop-like llama.cpp monitor and launch control. stdlib only."""
import argparse
import curses
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from llm_watchlib.paths import (CALIB, DEFAULT_DRAFT, DRAFTS, EVENTS, LAST_GOOD, LAUNCHES, LLAMA, LOG_DIR,
                                MODELS_DIR, OUT, POLL, PRESETS, SERVER_BIN, STATE, __version__)
from llm_watchlib.daemon import daemon
from llm_watchlib.estimate import (bottleneck_advice, estimate_launch, fit_params, last_good_label,
                                   load_calib, load_last_good, profile_key, save_calib, save_last_good)
from llm_watchlib.gguf import discover_models, inspect_model
from llm_watchlib.launch import (FIELDS, build_argv, default_params, find_draft, launch_server, load_launches,
                                 log_launch, next_field, params_diff, params_from_fp, spec_on, stop_server)
from llm_watchlib.logparse import LogReader, compact, log_oom, newest_log, oom_text, parse, wrap_log
from llm_watchlib.report import fmt, fstats, mean_of, report
from llm_watchlib.telemetry import (bottleneck_of, fingerprint, gpu, gpu_procs, header_live_line,
                                    proc_state, server_pid)
from llm_watchlib.tui import tui

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", action="version", version=f"llm-watch {__version__}")
    ap.add_argument("cmd", choices=["daemon", "tui", "report"])
    ap.add_argument("--poll", type=float, default=POLL)
    a = ap.parse_args()
    if a.cmd == "daemon": daemon(a.poll)
    elif a.cmd == "report": report()
    else: curses.wrapper(tui)
