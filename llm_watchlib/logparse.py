"""Log compact, parse, OOM scan, and TUI log reader."""
import re
import time
from pathlib import Path

from llm_watchlib.paths import LOG_DIR

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|\x1b\][^\x07]*(?:\x07|\x1b\\)|\x1b[P^_X][^\x1b]*\x1b\\|\x1b[()][0-9A-B]|\x1b.")
strip = lambda s: re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", ANSI.sub("", s))

RE = {
 "proc":  re.compile(r"task (\d+) \|\s+prompt processing, n_tokens =\s*(\d+), progress = ([\d.]+), t =\s*([\d.]+) s /\s*([\d.]+) tokens per second"),
 "peval": re.compile(r"task (\d+) \|\s+prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens .*?([\d.]+) tokens per second"),
 "eval":  re.compile(r"task (\d+) \|\s+eval time =\s*([\d.]+) ms /\s*(\d+) tokens .*?([\d.]+) tokens per second"),
 "gen":   re.compile(r"task (\d+) \|\s+n_gen =\s*(\d+), tg =\s*([\d.]+) t/s, tg_3s =\s*([\d.]+) t/s"),
 "sim":   re.compile(r"selected slot by LCP similarity, f_sim_best = ([\d.]+).*?f_keep = ([\d.]+)"),
 "lru":   re.compile(r"selected slot by LRU"),
 "graph": re.compile(r"task (\d+) \|\s+graphs reused =\s*(\d+)"),
 "realloc": re.compile(r"task (\d+) \|\s+graph reallocs =\s*(\d+)\s*/\s*(\d+)"),
 "load":  re.compile(r"loading model '([^']+)'"),
 "ctx":   re.compile(r"n_ctx_slot = (\d+)"),
 "release": re.compile(r"stop processing: n_tokens = (\d+)"),
 "reuse_dis": re.compile(r"cache_reuse is not supported"),
 "draft": re.compile(r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)"),
}

def compact(raw):
    s = re.sub(r"^\d+\.\d+\.\d+\.\d+\s+", "", raw)
    s = re.sub(r"slot\s+\S+\s*:\s*id\s+\d+\s*\|\s*task\s+(-?\d+)\s*\|", r"[\1]", s)
    s = re.sub(r"prompt processing, n_tokens =\s*(\d+), progress = ([\d.]+), t =\s*([\d.]+) s /\s*([\d.]+) tokens per second",
               lambda m: f"pre {m.group(1)} {float(m.group(2))*100:.0f}% {m.group(3)}s {m.group(4)}t/s", s)
    s = re.sub(r"n_gen =\s*(\d+), tg =\s*([\d.]+) t/s, tg_3s =\s*([\d.]+) t/s",
               lambda m: f"gen {m.group(1)} tg {m.group(2)}/{m.group(3)}", s)
    s = re.sub(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens \(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second\)",
               lambda m: f"PRE {m.group(2)}tok {float(m.group(1))/1000:.1f}s {m.group(3)}t/s", s)
    s = re.sub(r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) tokens \(\s*[\d.]+ ms per token,\s*([\d.]+) tokens per second\)",
               lambda m: f"DEC {m.group(2)}tok {float(m.group(1))/1000:.1f}s {m.group(3)}t/s", s)
    s = re.sub(r"total time =\s*([\d.]+) ms /\s*(\d+) tokens", lambda m: f"total {float(m.group(1))/1000:.1f}s {m.group(2)}tok", s)
    s = re.sub(r"graphs reused =\s*(\d+)", r"graphs \1", s)
    s = re.sub(r"graph reallocs =\s*(\d+)\s*/\s*(\d+).*", r"realloc \1/\2", s)
    s = re.sub(r"selected slot by LCP similarity, f_sim_best = ([\d.]+).*f_keep = ([\d.]+)", r"LCP sim \1 keep \2", s)
    s = re.sub(r"selected slot by LRU, n_tokens = (\d+), t_last = \d+", r"LRU n=\1", s)
    s = re.sub(r"stop processing: n_tokens = (\d+), truncated = (\d+)", r"stop n=\1 trunc=\2", s)
    s = re.sub(r"processing task, is_child = \d+", "task start", s)
    s = re.sub(r"allocating ([\d.]+) MiB on device \d+: cudaMalloc failed: out of memory",
               r"OOM: CUDA malloc failed, tried \1 MiB", s)
    s = re.sub(r"failed to allocate CUDA0 buffer of size (\d+)",
               lambda m: f"OOM: CUDA0 buffer alloc failed ({int(m.group(1)) // 1024 // 1024} MiB)", s)
    s = re.sub(r"failed to initialize the context: failed to allocate buffer for kv cache",
               "OOM: KV cache did not fit in VRAM", s)
    s = re.sub(r"failed to create context with model '([^']+)'",
               lambda m: f"context failed for {Path(m.group(1)).name}", s)
    s = re.sub(r"failed to create_context with model '([^']+)'",
               lambda m: f"load failed for {Path(m.group(1)).name}", s)
    s = re.sub(r"exiting due to model loading error", "EXIT: model loading error", s)
    s = re.sub(r"failed to fit params to free device memory:.*",
               "fit: params exceed free device memory", s)
    s = re.sub(r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)",
               lambda m: f"draft acc {float(m.group(1))*100:.0f}% {m.group(2)}/{m.group(3)} mean {m.group(4)}", s)
    if "OOM:" in s:
        parts = s.split()
        lv = parts[0] if parts and parts[0] in ("I", "W", "E", "D") else ""
        s = f"{lv} {s[s.find('OOM:'):]}".strip()
    return s.strip()

OOM_RE = re.compile(r"out of memory|cudaMalloc failed|failed to allocate CUDA|KV cache did not fit|OOM:", re.I)
OK_RE = re.compile(r"model loaded|server is listening|llama server listening|starting the main loop", re.I)

def oom_text(oom):
    s = re.sub(r"^[IWED]\s+", "", str(oom or "").strip())
    s = re.sub(r"^OOM:\s*", "", s, flags=re.I)
    return f"OOM: {s}" if s else "OOM: CUDA out of memory"

def log_oom(path=None, nbytes=12000):
    p = Path(path) if path else newest_log()
    if not p or not p.exists(): return None
    try:
        data = p.read_bytes()[-nbytes:].decode("utf-8", "replace")
    except Exception:
        return None
    last_ok = -1; hits = []
    for i, line in enumerate(data.splitlines()):
        raw = strip(line)
        s = compact(raw)
        if OK_RE.search(raw) or OK_RE.search(s):
            last_ok = i
        if OOM_RE.search(s) or OOM_RE.search(raw):
            hits.append((i, s or raw))
    hits = [(i, s) for i, s in hits if i > last_ok]
    if not hits: return None
    for _, s in hits:
        if "cudaMalloc" in s or "tried " in s or "KV cache" in s:
            return s
    return hits[0][1]

def newest_log():
    logs = sorted(LOG_DIR.glob("*.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None

def parse(line, cur, pending):
    m = RE["sim"].search(line)
    if m: pending["sim"] = float(m.group(1)); return None
    if RE["lru"].search(line): pending["sim"] = 0.0; return None
    if "launch_slot_" in line:
        cur["phase"] = "prefill"; cur.pop("prefill_live", None); cur["prefill_begin"] = True; return None
    m = RE["load"].search(line)
    if m:
        cur.pop("oom", None)
        return {"type": "load", "model": m.group(1)}
    m = RE["ctx"].search(line)
    if m: cur["ctx"] = int(m.group(1)); return None
    if RE["reuse_dis"].search(line): cur["reuse_disabled"] = True; return {"type": "alert", "kind": "cache_reuse_disabled"}
    if OOM_RE.search(line):
        cur["oom"] = compact(line) or line.strip()
        return {"type": "alert", "kind": "cuda_oom", "detail": cur["oom"]}
    m = RE["proc"].search(line)
    if m: cur["prefill_live"] = float(m.group(5)); cur["progress"] = float(m.group(3)); cur["ctx_used"] = int(m.group(2)); cur["ctx_base"] = int(m.group(2)); cur["phase"] = "prefill"; return None
    m = RE["gen"].search(line)
    if m:
        cur["live"] = {"task": int(m.group(1)), "tg": float(m.group(3)), "tg_3s": float(m.group(4))}
        cur["phase"] = "decode"
        cur["gen_cur"] = int(m.group(2))
        cur["ctx_used"] = cur.get("ctx_base", 0) + int(m.group(2)); return None
    m = RE["release"].search(line)
    if m:
        cur["ctx_used"] = int(m.group(1)); cur["ctx_base"] = 0; cur["gen_cur"] = 0; cur["phase"] = None
        cur["live"] = {"task": -1, "tg": 0.0, "tg_3s": 0.0}; cur.pop("prefill_live", None); return None
    m = RE["peval"].search(line)
    if m:
        t = int(m.group(1)); cur.setdefault("tasks", {}).setdefault(t, {})
        tps = float(m.group(4))
        cur["tasks"][t]["prefill_tps"] = tps; cur["tasks"][t]["prefill_tokens"] = int(m.group(3)); cur["ctx_base"] = int(m.group(3))
        cur["prefill_live"] = tps; cur["prefill_last"] = tps
        return None
    m = RE["graph"].search(line)
    if m:
        t = int(m.group(1)); cur.setdefault("tasks", {}).setdefault(t, {})
        cur["tasks"][t]["graphs_reused"] = int(m.group(2)); cur["graphs"] = int(m.group(2)); return None
    m = RE["realloc"].search(line)
    if m:
        t = int(m.group(1)); cur.setdefault("tasks", {}).setdefault(t, {})
        cur["tasks"][t]["realloc_changed"] = int(m.group(3)); cur["reallocs"] = int(m.group(2))
        return {"type": "alert", "kind": "vram_realloc_changed", "task": t} if int(m.group(3)) > 0 else None
    m = RE["draft"].search(line)
    if m:
        cur["draft_acc"] = float(m.group(1)); cur["draft_mean"] = float(m.group(4))
        return None
    m = RE["eval"].search(line)
    if m:
        t = int(m.group(1)); tk = cur.get("tasks", {}).pop(t, {}); sim = pending.pop("sim", None)
        return {"type": "task", "ts": time.time(), "task": t, "decode_tps": float(m.group(4)),
                "decode_tokens": int(m.group(3)), "prefill_tps": tk.get("prefill_tps"),
                "prefill_tokens": tk.get("prefill_tokens"), "f_sim": sim,
                "cold": (sim is not None and sim < 0.5), "graphs_reused": tk.get("graphs_reused"),
                "realloc_changed": tk.get("realloc_changed", 0)}
    return None

class LogReader:
    UNUSED = re.compile(r"model has unused tensor \S+ \(size = \d+ bytes\) -- ignoring")
    def __init__(self): self.fh = None; self.ino = None; self.buf = b""; self.unused = 0
    def _fmt(self, raw):
        if self.UNUSED.search(raw):
            self.unused += 1; return []
        out = []
        if self.unused:
            out.append(f"... {self.unused} unused tensors ignored"); self.unused = 0
        m = RE["load"].search(raw)
        if m:
            out.append(f"--- load {Path(m.group(1)).name} ---")
        out.append(compact(raw)); return out
    def poll(self):
        p = newest_log()
        if p is None: return []
        try: st = p.stat()
        except Exception: return []
        if self.fh is None or st.st_ino != self.ino or st.st_size < self.fh.tell():
            if self.fh: self.fh.close()
            self.fh = open(p, "rb"); self.ino = st.st_ino; self.buf = b""
            self.fh.seek(max(0, st.st_size - 200000))
            return [c for l in self.fh.read().split(b"\n") if l for c in self._fmt(strip(l.decode("utf-8", "replace")))]
        data = self.fh.read()
        if not data: return []
        self.buf += data
        parts = self.buf.split(b"\n"); self.buf = parts.pop()
        return [c for l in parts if l for c in self._fmt(strip(l.decode("utf-8", "replace")))]

def wrap_log(line, width):
    width = max(8, width)
    if len(line) <= width: return [line]
    out = []; s = line
    while s:
        if len(s) <= width:
            out.append(s); break
        cut = s.rfind(" ", 0, width + 1)
        if cut < width // 3: cut = width
        out.append(s[:cut].rstrip())
        s = s[cut:].lstrip()
    return out or [""]
