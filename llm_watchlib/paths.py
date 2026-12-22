"""Shared paths and constants."""
import os
from pathlib import Path

__version__ = "0.1.0b3"

LLAMA = Path(os.environ.get("LLAMA_DIR", Path.home() / "llama.cpp"))
LOG_DIR = LLAMA / "logs"; OUT = LLAMA / "watch"; OUT.mkdir(exist_ok=True)
MODELS_DIR = LLAMA / "models"; DRAFTS = LLAMA / "drafts"
SERVER_BIN = LLAMA / "build/bin/llama-server"
DEFAULT_DRAFT = DRAFTS / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"
EVENTS = OUT / "events.jsonl"; STATE = OUT / "state.json"; PRESETS = OUT / "presets.json"
CALIB = OUT / "calib.json"; LAUNCHES = OUT / "launches.jsonl"; LAST_GOOD = OUT / "last_good.json"
MAXH = 240; LOGW = 64; PARAMW = 64; TICK = 1.0; POLL = 1.0; RENDER_OFFSET = 0.5
VRAM_MARGIN_MIB = 256
KV_BPE = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}
_GGUF_CACHE = {}
RAMP8 = "▁▂▃▄▅▆▇█"; CLK = os.sysconf("SC_CLK_TCK")
