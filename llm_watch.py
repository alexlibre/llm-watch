#!/usr/bin/env python3
"""llm-watch: htop-like llama.cpp monitor and launch control. stdlib only."""
import os, sys, json, time, re, shlex, signal, subprocess, statistics, argparse, curses, urllib.request, struct
from pathlib import Path
from collections import deque

__version__ = "0.1.0a4"

LLAMA = Path(os.environ.get("LLAMA_DIR", Path.home() / "llama.cpp"))
LOG_DIR = LLAMA / "logs"; OUT = LLAMA / "watch"; OUT.mkdir(exist_ok=True)
MODELS_DIR = LLAMA / "models"; SERVER_BIN = LLAMA / "build/bin/llama-server"
EVENTS = OUT / "events.jsonl"; STATE = OUT / "state.json"; PRESETS = OUT / "presets.json"
MAXH = 240; LOGW = 64; PARAMW = 64; TICK = 1.0; POLL = 1.0; RENDER_OFFSET = 0.5
VRAM_MARGIN_MIB = 256
KV_BPE = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}
_GGUF_CACHE = {}
RAMP8 = "▁▂▃▄▅▆▇█"; CLK = os.sysconf("SC_CLK_TCK")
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

def proc_state(pid):
    try: return Path(f"/proc/{pid}/stat").read_text().split()[2]
    except Exception: return None

def server_pid():
    try:
        out = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()
        for tok in out:
            pid = int(tok)
            if proc_state(pid) not in (None, "Z"): return pid
        return None
    except Exception: return None

def reap_children():
    try:
        while True:
            pid, _ = os.waitpid(-1, os.WNOHANG)
            if pid <= 0: break
    except ChildProcessError:
        pass
    except Exception:
        pass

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

def fingerprint(pid):
    if not pid: return {}
    try: args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    except Exception: return {}
    a = " ".join(args)
    g = lambda pat: (re.search(pat, a).group(1) if re.search(pat, a) else None)
    blk = re.search(r"blk\\\.\(([\d|]+)\)", a)
    ub = re.findall(r"--ubatch-size (\d+)", a); kv = re.findall(r"--cache-type-k (\w+)", a)
    return {"alias": g(r"--alias (\S+)") or "?", "model": (g(r"--model (\S+)") or "?").split("/")[-1],
            "cmoe": "-cmoe" in args, "cache_mib": int(g(r"--moe-cache-mib (\d+)") or 0),
            "gpu_expert_layers": len(blk.group(1).split("|")) if blk else 0,
            "exps_cpu": "exps=CPU" in a, "ubatch": int(ub[-1]) if ub else 0,
            "ctx": int(g(r"--ctx-size (\d+)") or 0), "kv": kv[-1] if kv else "?"}

def gpu():
    try:
        q = "temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,memory.total,clocks_event_reasons.active,pstate,pcie.link.gen.current,pcie.link.width.current"
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout.strip().split(",")
        t, c, p, u, mu, mt, reasons, ps, gen, wid = [x.strip() for x in r]
        return {"temp": float(t), "mhz": int(c), "watt": float(p), "util": int(u),
                "vram_used": int(mu), "vram_total": int(mt), "reasons": reasons,
                "pstate": ps, "pcie_gen": gen, "pcie_width": wid,
                "llama_mib": 0, "other_mib": int(mu)}
    except Exception: return {}

def gpu_procs():
    llama = other = 0
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        live = server_pid()
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 3: continue
            try: pid, mem = int(parts[0]), int(float(parts[2]))
            except Exception: continue
            if live and pid == live: llama += mem
            else: other += mem
    except Exception:
        pass
    return llama, other

def pcie_bus():
    try:
        out = subprocess.run(["nvidia-smi", "dmon", "-c", "1", "-s", "t"], capture_output=True, text=True, timeout=4).stdout
        for line in out.splitlines():
            if line.startswith("#") or not line.strip(): continue
            f = line.split()
            if len(f) >= 3: return {"rx": int(f[-2]), "tx": int(f[-1])}
    except Exception: pass
    return {}

def proc_stats(pid, prev, dt):
    d = {}
    try:
        st = Path(f"/proc/{pid}/stat").read_text().split()
        ticks = int(st[13]) + int(st[14])
        if prev.get("ticks") is not None and dt > 0:
            d["cpu"] = round((ticks - prev["ticks"]) / CLK / dt * 100, 1)
        d["ticks"] = ticks
        up = float(Path("/proc/uptime").read_text().split()[0])
        d["uptime"] = int(up - int(st[21]) / CLK)
        status = Path(f"/proc/{pid}/status").read_text()
        m = re.search(r"VmRSS:\s+(\d+)", status); d["rss"] = int(m.group(1)) // 1024 if m else 0
        m = re.search(r"Threads:\s+(\d+)", status); d["threads"] = int(m.group(1)) if m else 0
        io = Path(f"/proc/{pid}/io").read_text()
        rb = int(re.search(r"read_bytes:\s+(\d+)", io).group(1)); wb = int(re.search(r"write_bytes:\s+(\d+)", io).group(1))
        if prev.get("rb") is not None and dt > 0:
            d["ssd_r"] = round((rb - prev["rb"]) / 1e6 / dt, 1); d["ssd_w"] = round((wb - prev["wb"]) / 1e6 / dt, 1)
        d["rb"], d["wb"] = rb, wb
    except Exception: pass
    return d

def sys_stats():
    d = {}
    try:
        mi = Path("/proc/meminfo").read_text()
        d["avail"] = int(re.search(r"MemAvailable:\s+(\d+)", mi).group(1)) // 1024
        d["cached"] = int(re.search(r"Cached:\s+(\d+)", mi).group(1)) // 1024
        d["load"] = Path("/proc/loadavg").read_text().split()[0]
        for kind in ("io", "memory"):
            txt = Path(f"/proc/pressure/{kind}").read_text()
            m = re.search(r"some avg10=(\d+\.\d+)", txt); d[f"psi_{kind}"] = float(m.group(1)) if m else 0.0
    except Exception: pass
    return d

def http_json(port, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=1.5) as r:
            return json.loads(r.read().decode())
    except Exception: return None

def http_text(port, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=1.5) as r:
            return r.read().decode()
    except Exception: return None

def newest_log():
    logs = sorted(LOG_DIR.glob("*.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None

def discover_models():
    ms = sorted(MODELS_DIR.glob("*/*/*.gguf")) + sorted(MODELS_DIR.glob("*/*.gguf"))
    seen = []
    for m in ms:
        if m.name.endswith("00001-of-00002.gguf") or "-of-" not in m.name:
            if m not in seen: seen.append(m)
    return seen or [Path("/nonexistent.gguf")]

def new_stats():
    mk = lambda nb: {"n": 0, "sum": 0.0, "min": float("inf"), "max": 0.0, "hist": [0]*nb}
    return {"decode": mk(7), "prefill_cold": mk(7), "prefill_warm": mk(7),
            "cold_n": 0, "warm_n": 0, "sim_hist": [0, 0, 0], "gen_tokens": 0, "in_tokens": 0}

def bump(d, val, buckets):
    d["n"] += 1; d["sum"] += val; d["min"] = min(d["min"], val); d["max"] = max(d["max"], val)
    for i, (lo, hi) in enumerate(zip(buckets, buckets[1:])):
        if lo <= val < hi: d["hist"][i] += 1; break

def parse(line, cur, pending):
    m = RE["sim"].search(line)
    if m: pending["sim"] = float(m.group(1)); return None
    if RE["lru"].search(line): pending["sim"] = 0.0; return None
    if "launch_slot_" in line: cur["phase"] = "prefill"; return None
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
    if m: cur["ctx_used"] = int(m.group(1)); cur["ctx_base"] = 0; cur["gen_cur"] = 0; cur["phase"] = None; cur["live"] = {"task": -1, "tg": 0.0, "tg_3s": 0.0}; return None
    m = RE["peval"].search(line)
    if m:
        t = int(m.group(1)); cur.setdefault("tasks", {}).setdefault(t, {})
        cur["tasks"][t]["prefill_tps"] = float(m.group(4)); cur["tasks"][t]["prefill_tokens"] = int(m.group(3)); cur["ctx_base"] = int(m.group(3)); return None
    m = RE["graph"].search(line)
    if m:
        t = int(m.group(1)); cur.setdefault("tasks", {}).setdefault(t, {})
        cur["tasks"][t]["graphs_reused"] = int(m.group(2)); cur["graphs"] = int(m.group(2)); return None
    m = RE["realloc"].search(line)
    if m:
        t = int(m.group(1)); cur.setdefault("tasks", {}).setdefault(t, {})
        cur["tasks"][t]["realloc_changed"] = int(m.group(3)); cur["reallocs"] = int(m.group(2))
        return {"type": "alert", "kind": "vram_realloc_changed", "task": t} if int(m.group(3)) > 0 else None
    m = RE["eval"].search(line)
    if m:
        t = int(m.group(1)); tk = cur.get("tasks", {}).pop(t, {}); sim = pending.pop("sim", None)
        return {"type": "task", "ts": time.time(), "task": t, "decode_tps": float(m.group(4)),
                "decode_tokens": int(m.group(3)), "prefill_tps": tk.get("prefill_tps"),
                "prefill_tokens": tk.get("prefill_tokens"), "f_sim": sim,
                "cold": (sim is not None and sim < 0.5), "graphs_reused": tk.get("graphs_reused"),
                "realloc_changed": tk.get("realloc_changed", 0)}
    return None

def daemon(poll=POLL):
    cur = {"tasks": {}, "live": {}}; pending = {}
    rings = {k: [] for k in ("tg", "prefill", "watt", "util", "temp", "vram", "cpu", "ssd_r", "tx")}
    stats = new_stats(); sims = []; run_key = None
    path = newest_log(); fh = open(path) if path else None; ino = path.stat().st_ino if path else None
    seed = True
    if fh: fh.seek(max(0, path.stat().st_size - 300000))
    last_pid = None; next_poll = float(int(time.time()) + 1); prev = {}; prev_t = time.time()
    prev_tok = {}; port = 8080
    while True:
        p = newest_log()
        if p and (fh is None or p.stat().st_ino != ino or p.stat().st_size < (fh.tell() if fh else 0)):
            if fh: fh.close()
            fh = open(p); ino = p.stat().st_ino; fh.seek(0); cur = {"tasks": {}, "live": {}}
        if fh:
            for line in fh:
                ev = parse(strip(line), cur, pending)
                if not ev: continue
                if ev["type"] == "task":
                    ev["run"] = cur.get("run", {})
                    sims.append(ev["f_sim"] if ev["f_sim"] is not None else 0.0); sims[:] = sims[-50:]
                    if ev.get("decode_tps"): bump(stats["decode"], ev["decode_tps"], [0,10,20,30,40,50,999])
                    if ev.get("prefill_tps"): bump(stats["prefill_cold" if ev.get("cold") else "prefill_warm"], ev["prefill_tps"], [0,100,200,300,400,500,9999])
                    stats["gen_tokens"] += ev.get("decode_tokens", 0) or 0
                    stats["in_tokens"] += ev.get("prefill_tokens", 0) or 0
                    if ev.get("cold"): stats["cold_n"] += 1
                    else: stats["warm_n"] += 1
                    s = ev.get("f_sim") or 0.0
                    stats["sim_hist"][0 if s < 0.5 else (2 if s >= 0.9 else 1)] += 1
                if not seed:
                    with open(EVENTS, "a") as f: f.write(json.dumps(ev) + "\n")
        seed = False
        now = time.time()
        if now >= next_poll:
            dt = now - prev_t; prev_t = now; next_poll += poll
            pid = server_pid()
            if pid != last_pid:
                changed = last_pid is not None
                last_pid = pid; cur["run"] = fingerprint(pid); cur["run"]["pid"] = pid; prev = {}
                key = json.dumps(cur["run"], sort_keys=True)
                if changed and key != run_key: stats = new_stats(); rings = {k: [] for k in rings}; sims = []
                run_key = key
            g = gpu(); live = cur.get("live", {})
            llama_mib, other_mib = gpu_procs()
            if g:
                g["llama_mib"] = llama_mib
                # graphics apps are in memory.used but not always in compute-apps
                used = g.get("vram_used") or 0
                g["other_mib"] = max(other_mib, max(0, used - llama_mib))
            pr = proc_stats(pid, prev, dt) if pid else {}; prev.update({k: pr[k] for k in ("ticks", "rb", "wb") if k in pr})
            sy = sys_stats(); bus = pcie_bus()
            phase = cur.get("phase")
            tg_v = live.get("tg") if phase == "decode" else 0
            pre_v = cur.get("prefill_live") if phase == "prefill" else 0
            for k, v in (("tg", tg_v), ("prefill", pre_v),
                         ("watt", g.get("watt")), ("util", g.get("util")), ("temp", g.get("temp")), ("vram", g.get("vram_used")),
                         ("cpu", pr.get("cpu")), ("ssd_r", pr.get("ssd_r")), ("tx", bus.get("tx"))):
                rings[k].append(0 if v is None else v); rings[k][:] = rings[k][-MAXH:]
            alerts = []
            if g.get("temp", 0) >= 80: alerts.append("gpu_hot")
            if g.get("reasons", "0x0") not in ("0x0", "0x0000000000000000", "0x400", "0x0000000000000400"): alerts.append("throttle:" + g["reasons"])
            if cur.get("reuse_disabled"): alerts.append("cache_reuse_disabled")
            oom = cur.get("oom") or log_oom(p)
            if oom and not pid: alerts.append("cuda_oom")
            hit = sum(1 for s in sims if s >= 0.9) / len(sims) if sims else None
            srv = {}
            slots = http_json(port, "/slots")
            if isinstance(slots, list):
                srv["processing"] = sum(1 for s in slots if s.get("is_processing")); srv["slots"] = len(slots)
            mt = http_text(port, "/metrics")
            if mt:
                def mv(name):
                    m = re.search(rf'^llamacpp:{name}\s+([\d.e+]+)', mt, re.M)
                    return float(m.group(1)) if m else None
                pt, pd = mv("prompt_tokens_total"), mv("predicted_tokens_total")
                if pt is not None and prev_tok.get("pt") is not None and dt > 0:
                    srv["prompt_tps"] = round((pt - prev_tok["pt"]) / dt, 1)
                if pd is not None and prev_tok.get("pd") is not None and dt > 0:
                    srv["pred_tps"] = round((pd - prev_tok["pd"]) / dt, 1)
                prev_tok["pt"], prev_tok["pd"] = pt, pd
                m = re.search(r'^llamacpp:requests_processing\s+(\d+)', mt, re.M)
                if m: srv["processing"] = int(m.group(1))
            ctx = cur.get("ctx") or cur.get("run", {}).get("ctx") or 0
            used = cur.get("ctx_used", 0)
            cpu = pr.get("cpu", 0) or 0; util = g.get("util", 0) or 0; tx = bus.get("tx", 0) or 0
            bn, bn_detail = bottleneck_of(util, cpu, tx)
            in_add = cur.get("ctx_base", 0) if phase == "prefill" and not prev_tok.get("pt") else 0
            gen_add = cur.get("gen_cur", 0) if phase == "decode" and not prev_tok.get("pd") else 0
            llm = {"ctx": ctx, "used": used, "fill": round(used / ctx * 100, 1) if ctx else 0,
                   "hit": hit, "graphs": cur.get("graphs"), "reallocs": cur.get("reallocs"),
                   "cold": stats["cold_n"], "warm": stats["warm_n"], "gen": int(prev_tok.get("pd") or stats["gen_tokens"]) + gen_add,
                   "in": int(prev_tok.get("pt") or stats["in_tokens"]) + in_add, "bottleneck": bn,
                   "bottleneck_detail": bn_detail, "decode": stats["decode"],
                   "prefill_cold": stats["prefill_cold"], "prefill_warm": stats["prefill_warm"]}
            state = {"ts": now, "run": cur.get("run", {}), "gpu": g,
                     "live": {"task": live.get("task"), "tg": tg_v, "tg_3s": live.get("tg_3s") if phase == "decode" else 0},
                     "hist": rings, "stats": stats, "cache_hit_rate": hit, "progress": cur.get("progress"),
                     "alerts": alerts, "oom": oom if (oom and not pid) else None,
                     "log": str(p) if p else None, "server_pid": pid,
                     "proc": pr, "sys": sy, "bus": bus, "srv": srv, "llm": llm}
            tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(state)); tmp.replace(STATE)
        time.sleep(0.05)

def load_events():
    if not EVENTS.exists(): return []
    return [json.loads(l) for l in EVENTS.read_text().splitlines() if l.strip()]

def report():
    tasks = [e for e in load_events() if e["type"] == "task"]; groups = {}
    for t in tasks:
        r = t.get("run", {})
        groups.setdefault((r.get("alias","?"), r.get("cmoe"), r.get("cache_mib"), r.get("gpu_expert_layers"), r.get("ubatch"), r.get("kv")), []).append(t)
    print(f"{'profile':<26}{'cmoe':<6}{'cacheMiB':<9}{'gpuExp':<7}{'ub':<6}{'kv':<6}{'n':<5}{'coldTPS':<9}{'warmTPS':<9}{'decTPS':<8}{'hit%':<6}")
    for k, ts in sorted(groups.items()):
        cold = [t["prefill_tps"] for t in ts if t.get("cold") and t.get("prefill_tps")]
        warm = [t["prefill_tps"] for t in ts if not t.get("cold") and t.get("prefill_tps")]
        dec = [t["decode_tps"] for t in ts if t.get("decode_tps")]
        hit = sum(1 for t in ts if (t.get("f_sim") or 0) >= 0.9) / len(ts) * 100
        med = lambda x: round(statistics.median(x), 1) if x else "-"
        print(f"{str(k[0]):<26}{str(k[1]):<6}{str(k[2]):<9}{str(k[3]):<7}{str(k[4]):<6}{str(k[5]):<6}{len(ts):<5}{str(med(cold)):<9}{str(med(warm)):<9}{str(med(dec)):<8}{hit:<6.0f}")

def fstats(d):
    if not d or d["n"] == 0: return "n=0"
    return f"n={d['n']} mean={d['sum']/d['n']:.1f} min={d['min']:.1f} max={d['max']:.1f}"

def mean_of(d):
    return d["sum"] / d["n"] if d and d["n"] else 0.0

def bottleneck_of(util, cpu, tx):
    util = util or 0; cpu = cpu or 0; tx = tx or 0
    if util < 5 and cpu < 5:
        return "idle", f"idle: GPU {util:.0f}% CPU {cpu:.0f}%"
    if tx > 400:
        return "PCIe-upload", f"PCIe-upload: tx {tx:.0f} MB/s"
    if cpu > 80 and util < 60:
        return "CPU-experts", f"CPU-experts: CPU {cpu:.0f}% GPU {util:.0f}%"
    if util > 80:
        return "GPU", f"GPU-bound: util {util:.0f}%"
    return "mixed", f"mixed: GPU {util:.0f}% CPU {cpu:.0f}% tx {tx:.0f} MB/s"

def header_live_line(g, live, hr, llm, width):
    hit = f"{hr * 100:.0f}%" if hr is not None else "-"
    tg = live.get("tg", "-"); tg3 = live.get("tg_3s", "-")
    core = (f"VRAM {g.get('vram_used', '-')}/{g.get('vram_total', '-')}MiB | "
            f"tg {tg} t/s (3s {tg3}) | power {g.get('watt', '-')}W | "
            f"temp {g.get('temp', '-')}C | util {g.get('util', '-')}% | hit {hit}")
    detail = llm.get("bottleneck_detail") or llm.get("bottleneck") or "-"
    tag = llm.get("bottleneck") or "-"
    room = max(0, width - 4)
    candidates = [
        f"{core} | {detail}",
        (f"VRAM {g.get('vram_used', '-')}/{g.get('vram_total', '-')} | "
         f"tg {tg} | {g.get('watt', '-')}W {g.get('temp', '-')}C "
         f"u{g.get('util', '-')}% hit {hit} | {detail}"),
        (f"VRAM {g.get('vram_used', '-')}/{g.get('vram_total', '-')} "
         f"tg {tg} u{g.get('util', '-')}% | {detail}"),
        f"{core} | {tag}",
        detail,
    ]
    for c in candidates:
        if len(c) <= room: return c
    return candidates[2][:room]

def fmt(n):
    return f"{int(n):,}".replace(",", " ")

class LogReader:
    UNUSED = re.compile(r"model has unused tensor \S+ \(size = \d+ bytes\) -- ignoring")
    def __init__(self): self.fh = None; self.ino = None; self.buf = b""; self.unused = 0
    def _fmt(self, raw):
        if self.UNUSED.search(raw):
            self.unused += 1; return []
        out = []
        if self.unused:
            out.append(f"... {self.unused} unused tensors ignored"); self.unused = 0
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

def _gguf_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")

def _gguf_skip(f, t):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sizes: f.read(sizes[t]); return
    if t == 8:
        n = struct.unpack("<Q", f.read(8))[0]; f.read(n); return
    if t == 9:
        at = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n): _gguf_skip(f, at)
        return
    raise ValueError(f"gguf type {t}")

def _gguf_val(f, t):
    if t == 0: return struct.unpack("<B", f.read(1))[0]
    if t == 1: return struct.unpack("<b", f.read(1))[0]
    if t == 2: return struct.unpack("<H", f.read(2))[0]
    if t == 3: return struct.unpack("<h", f.read(2))[0]
    if t == 4: return struct.unpack("<I", f.read(4))[0]
    if t == 5: return struct.unpack("<i", f.read(4))[0]
    if t == 6: return struct.unpack("<f", f.read(4))[0]
    if t == 7: return bool(struct.unpack("<B", f.read(1))[0])
    if t == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")
    if t == 9:
        at = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 64 and at != 8:
            return [_gguf_val(f, at) for _ in range(n)]
        for _ in range(n): _gguf_skip(f, at)
        return None
    if t == 10: return struct.unpack("<Q", f.read(8))[0]
    if t == 11: return struct.unpack("<q", f.read(8))[0]
    if t == 12: return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"gguf type {t}")

def gguf_shards(path):
    path = Path(path)
    m = re.search(r"^(.*)-(\d+)-of-(\d+)\.gguf$", path.name, re.I)
    if not m: return [path] if path.exists() else []
    stem, width, n = m.group(1), len(m.group(2)), int(m.group(3))
    out = []
    for i in range(1, n + 1):
        p = path.with_name(f"{stem}-{i:0{width}d}-of-{n:0{width}d}.gguf")
        if p.exists(): out.append(p)
    return out or ([path] if path.exists() else [])

def _parse_gguf_file(path):
    with path.open("rb") as f:
        if f.read(4) != b"GGUF": raise ValueError("not gguf")
        struct.unpack("<I", f.read(4))
        nt, nk = struct.unpack("<QQ", f.read(16))
        kv = {}
        for _ in range(nk):
            k = _gguf_str(f); t = struct.unpack("<I", f.read(4))[0]
            kv[k] = _gguf_val(f, t)
        tensors = []
        for _ in range(nt):
            name = _gguf_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            f.read(8 * nd)
            f.read(4)
            off = struct.unpack("<Q", f.read(8))[0]
            tensors.append((name, off))
        align = int(kv.get("general.alignment") or 32)
        pos = f.tell(); data_start = (pos + align - 1) // align * align
    fs = path.stat().st_size
    order = sorted(tensors, key=lambda x: x[1])
    sized = []
    for i, (name, off) in enumerate(order):
        end = order[i + 1][1] if i + 1 < len(order) else max(0, fs - data_start)
        sized.append((name, max(0, end - off)))
    return kv, sized

def inspect_model(path):
    path = Path(path)
    shards = gguf_shards(path)
    if not shards: return None
    key = tuple((str(p), p.stat().st_mtime, p.stat().st_size) for p in shards)
    hit = _GGUF_CACHE.get(str(path))
    if hit and hit[0] == key: return hit[1]
    kv, tensors = {}, []
    try:
        for i, sh in enumerate(shards):
            k, ts = _parse_gguf_file(sh)
            if i == 0: kv = k
            tensors.extend(ts)
    except Exception:
        return None
    arch = kv.get("general.architecture") or ""
    def ak(name, default=0):
        return kv.get(f"{arch}.{name}", kv.get(name, default))
    info = {
        "arch": arch, "kv": kv, "tensors": tensors,
        "n_layer": int(ak("block_count", 0) or 0),
        "n_embd": int(ak("embedding_length", 0) or 0),
        "n_head": int(ak("attention.head_count", 0) or 0),
        "n_head_kv": int(ak("attention.head_count_kv", ak("attention.head_count", 0)) or 0),
        "key_len": int(ak("attention.key_length", 0) or 0),
        "val_len": int(ak("attention.value_length", 0) or 0),
        "idx_heads": int(ak("attention.indexer.head_count", 0) or 0),
        "idx_key": int(ak("attention.indexer.key_length", 0) or 0),
        "bytes": sum(sz for _, sz in tensors) or sum(p.stat().st_size for p in shards),
    }
    if not info["key_len"] and info["n_embd"] and info["n_head"]:
        info["key_len"] = info["val_len"] = info["n_embd"] // max(1, info["n_head"])
    kv_layers, recr_layers = set(), set()
    for name, _ in tensors:
        m = re.match(r"blk\.(\d+)\.(.+)", name)
        if not m: continue
        il, rest = int(m.group(1)), m.group(2)
        if rest.startswith("attn_k"): kv_layers.add(il)
        if rest.startswith("ssm_"): recr_layers.add(il)
    info["n_kv_layers"] = len(kv_layers) or info["n_layer"]
    info["n_recr_layers"] = len(recr_layers)
    _GGUF_CACHE[str(path)] = (key, info)
    return info

def _layer_of(name):
    m = re.match(r"blk\.(\d+)\.", name)
    return int(m.group(1)) if m else None

def _is_routed_expert(name):
    return bool(re.search(r"ffn_(gate|up|down)_exps(?:\.|_)", name))

def estimate_launch(p, gpu=None, sysinfo=None):
    gpu = gpu or {}; sysinfo = sysinfo or {}
    info = inspect_model(p.get("model") or "")
    n_layer = (info or {}).get("n_layer") or 0
    ngl = int(p.get("ngl") or 0)
    gpu_exp = int(p.get("gpu_expert_layers") or 0)
    exps_cpu = bool(p.get("exps_cpu")); cmoe = bool(p.get("cmoe"))
    weights_gpu = weights_cpu = expert_gpu = 0
    if info:
        for name, sz in info["tensors"]:
            il = _layer_of(name)
            on_gpu = True
            if "per_layer_token_embd" in name or name.startswith("token_embd"):
                on_gpu = False
            elif il is not None:
                on_gpu = ngl > 0 and il >= max(0, n_layer - ngl)
            elif ngl <= 0:
                on_gpu = False
            if on_gpu and _is_routed_expert(name):
                if il is not None and il < gpu_exp: on_gpu = True
                elif exps_cpu or cmoe: on_gpu = False
            if on_gpu:
                weights_gpu += sz
                if _is_routed_expert(name): expert_gpu += sz
            else:
                weights_cpu += sz
    else:
        try: total = Path(p["model"]).stat().st_size
        except Exception: total = 0
        weights_gpu = int(total * min(1.0, ngl / max(1, n_layer or 99)) * 0.15)
        weights_cpu = max(0, total - weights_gpu)
    bpe_k = KV_BPE.get(p.get("kv_k"), 2.0); bpe_v = KV_BPE.get(p.get("kv_v"), 2.0)
    n_kv_layers = (info or {}).get("n_kv_layers") or n_layer or 1
    n_head_kv = (info or {}).get("n_head_kv") or 8
    key_len = (info or {}).get("key_len") or 128
    val_len = (info or {}).get("val_len") or key_len
    ctx = int(p.get("ctx") or 0); parallel = max(1, int(p.get("parallel") or 1))
    kv_bytes = n_kv_layers * ctx * parallel * n_head_kv * (key_len * bpe_k + val_len * bpe_v)
    idx_bytes = 0
    if info and info.get("idx_heads") and info.get("idx_key"):
        idx_bytes = n_kv_layers * ctx * parallel * info["idx_heads"] * info["idx_key"] * bpe_k
    recr = (info or {}).get("n_recr_layers") or 0
    n_embd = (info or {}).get("n_embd") or 4096
    ssm_bytes = recr * parallel * n_embd * 128 * 4
    cache_bytes = int(p.get("cache_mib") or 0) * 1024 * 1024 if cmoe else 0
    ubatch = int(p.get("ubatch") or 512)
    compute = int((128 + ubatch * n_embd * 32 / 1024 / 1024) * 1024 * 1024)
    overhead = 384 * 1024 * 1024
    vram = weights_gpu + kv_bytes + idx_bytes + ssm_bytes + cache_bytes + compute + overhead
    ram = weights_cpu + (0 if p.get("load_mode") == "mmap" else weights_cpu)
    def mib(b): return int(round(b / 1024 / 1024))
    total = gpu.get("vram_total"); used = gpu.get("vram_used")
    llama_mib = gpu.get("llama_mib")
    other = gpu.get("other_mib")
    if other is None and isinstance(used, (int, float)):
        other = max(0, int(used) - int(llama_mib or 0))
    usable = None
    if isinstance(total, (int, float)):
        usable = int(total) - int(other or 0)
    rows = [
        ("GPU weights", mib(weights_gpu), False),
        ("GPU experts", mib(expert_gpu), False),
        ("KV cache", mib(kv_bytes), False),
        ("idx / SSM", mib(idx_bytes + ssm_bytes), False),
        ("MoE cache", mib(cache_bytes), False),
        ("compute+CUDA", mib(compute + overhead), False),
        ("VRAM estimate", mib(vram), False),
        ("GPU capacity", total if total is not None else "-", False),
        ("other GPU apps", other if other is not None else "-", False),
        ("GPU usable", usable if usable is not None else "-", False),
        ("GPU used now", used if used is not None else "-", False),
        ("llama VRAM now", int(llama_mib) if llama_mib else "-", False),
    ]
    over = False
    tight = False
    if usable is not None:
        head = usable - mib(vram)
        over = mib(vram) > usable
        tight = (not over) and head < VRAM_MARGIN_MIB
        rows.append(("VRAM headroom", head, over or tight))
        rows[6] = ("VRAM estimate", mib(vram), over)
        rows[9] = ("GPU usable", usable, over)
    ram_mib = mib(weights_cpu)
    avail = sysinfo.get("avail")
    mmap = p.get("load_mode") == "mmap"
    rows.append(("RAM mapped" if mmap else "RAM weights", ram_mib, False))
    if avail is not None:
        ram_over = (not mmap) and ram_mib > int(avail)
        rows.append(("RAM available", int(avail), False))
        if mmap:
            rows.append(("RAM note", "mmap", False))
        else:
            rows.append(("RAM headroom", int(avail) - ram_mib, ram_over))
    note = (f"ctx {ctx} x parallel {parallel} x {p.get('kv_k')}/{p.get('kv_v')} x {n_kv_layers} KV layers"
            f" | ngl {ngl} gpuExp {gpu_exp} cmoe {cmoe} | margin {VRAM_MARGIN_MIB} MiB")
    return {"rows": rows, "over": over, "tight": tight, "note": note, "parsed": bool(info),
            "vram_mib": mib(vram), "usable": usable, "arch": (info or {}).get("arch") or "?"}

FIELDS = [
 ("model", "model", "model"), ("alias", "alias", "str"),
 ("ngl", "n-gpu-layers", "int", 1, 1, 99),
 ("gpu_expert_layers", "gpu expert layers", "int", 1, 0, 48),
 ("exps_cpu", "exps=CPU static", "bool"), ("cmoe", "-cmoe dynamic cache", "bool"),
 ("cache_mib", "moe-cache-mib", "int", 100, 0, 8000),
 ("cache_share", "moe-cache-cpu-share", "float", 0.1, 0.0, 1.0),
 ("ctx", "ctx-size", "int", 4096, 2048, 131072),
 ("kv_k", "cache-type-k", "select", ["f16", "q8_0", "q4_0"]),
 ("kv_v", "cache-type-v", "select", ["f16", "q8_0", "q4_0"]),
 ("batch", "batch-size", "int", 256, 256, 8192),
 ("ubatch", "ubatch-size", "int", 256, 128, 8192),
 ("threads", "threads", "int", 1, 1, 32), ("threads_batch", "threads-batch", "int", 1, 1, 32),
 ("parallel", "parallel", "int", 1, 1, 8),
 ("fa", "flash-attn", "select", ["on", "off", "auto"]),
 ("load_mode", "load-mode", "select", ["mmap", "none"]), ("lazy", "lazy-mode", "bool"),
 ("cache_reuse", "cache-reuse", "int", 64, 0, 4096),
 ("n_predict", "n predict", "int", 1024, 256, 65536),
 ("temp", "temp", "float", 0.05, 0.0, 2.0), ("top_p", "top-p", "float", 0.05, 0.0, 1.0),
 ("top_k", "top-k", "int", 1, 0, 100), ("min_p", "min-p", "float", 0.05, 0.0, 1.0),
 ("port", "port", "int", 1, 1024, 65535),
]

def default_params(fp=None):
    model = str(discover_models()[0])
    p = {"model": model, "alias": Path(model).parent.parent.name, "ngl": 99, "gpu_expert_layers": 6,
         "exps_cpu": True, "cmoe": False, "cache_mib": 1200, "cache_share": 0.5, "ctx": 86016,
         "kv_k": "q8_0", "kv_v": "q8_0", "batch": 2048, "ubatch": 1024, "threads": 8, "threads_batch": 16,
         "parallel": 1, "fa": "on", "load_mode": "mmap", "lazy": True, "cache_reuse": 256,
         "n_predict": 16384, "temp": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "port": 8080,
         "host": "127.0.0.1"}
    if fp:
        for k in ("ctx", "ubatch", "cache_mib"):
            if fp.get(k): p[k] = fp[k]
        if fp.get("kv"): p["kv_k"] = p["kv_v"] = fp["kv"]
        if fp.get("gpu_expert_layers") is not None: p["gpu_expert_layers"] = fp["gpu_expert_layers"]
        p["cmoe"] = bool(fp.get("cmoe")); p["exps_cpu"] = bool(fp.get("exps_cpu"))
        if fp.get("alias") and fp["alias"] != "?": p["alias"] = fp["alias"]
    return p

def build_argv(p):
    a = [str(SERVER_BIN), "--model", p["model"], "--alias", p["alias"], "--host", p.get("host", "127.0.0.1"),
         "--port", str(p["port"]), "--n-gpu-layers", str(p["ngl"]), "--ctx-size", str(p["ctx"]),
         "--cache-type-k", p["kv_k"], "--cache-type-v", p["kv_v"], "--threads", str(p["threads"]),
         "--threads-batch", str(p["threads_batch"]), "--batch-size", str(p["batch"]), "--ubatch-size", str(p["ubatch"]),
         "--parallel", str(p["parallel"]), "--flash-attn", p["fa"], "--jinja", "--cache-prompt",
         "--cache-reuse", str(p["cache_reuse"]), "--load-mode", p["load_mode"],
         "--lazy-mode", "on" if p["lazy"] else "off", "-n", str(p["n_predict"]),
         "--temp", str(p["temp"]), "--top-p", str(p["top_p"]), "--top-k", str(p["top_k"]),
         "--min-p", str(p["min_p"]), "--slots", "--metrics", "--log-file", str(LOG_DIR / (p["alias"] + ".log"))]
    ot = []
    if p["gpu_expert_layers"] > 0:
        ot.append("blk\\.(" + "|".join(str(i) for i in range(p["gpu_expert_layers"])) + ")\\.ffn_.*exps=CUDA0")
    if p["exps_cpu"]: ot.append("exps=CPU")
    ot.append("per_layer_token_embd=CPU")
    a += ["-ot", ",".join(ot)]
    if p["cmoe"]: a += ["-cmoe", "--moe-cache-mib", str(p["cache_mib"]), "--moe-cache-cpu-share", str(p["cache_share"])]
    return a

def stop_server():
    pid = server_pid()
    if not pid:
        reap_children(); return None
    try: os.kill(pid, signal.SIGTERM)
    except Exception: pass
    for _ in range(30):
        if proc_state(pid) in (None, "Z"): break
        time.sleep(0.2)
    if proc_state(pid) not in (None, "Z"):
        try: os.kill(pid, signal.SIGKILL)
        except Exception: pass
        time.sleep(0.2)
    reap_children()
    return pid

def launch_server(p):
    p = dict(p); p["alias"] = re.sub(r"[^A-Za-z0-9._-]", "_", p["alias"])[:64]
    stop_server()
    argv = build_argv(p)
    lf = open(LOG_DIR / (p["alias"] + ".log"), "ab")
    proc = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd=str(LLAMA))
    return proc.pid, argv

def _dlg_begin(stdscr):
    curses.curs_set(1); stdscr.nodelay(False)

def _dlg_end(stdscr):
    curses.curs_set(0); stdscr.nodelay(True)

def prompt(stdscr, title, initial="", maxlen=512):
    _dlg_begin(stdscr)
    h, w = stdscr.getmaxyx()
    bw = min(w - 4, max(48, min(w - 4, max(len(title) + 10, min(len(initial) + 6, w - 4)))))
    bh = 4
    win = curses.newwin(bh, bw, max(0, (h - bh) // 2), max(0, (w - bw) // 2))
    win.keypad(True); win.box()
    hint = " Enter ok   Esc cancel   arrows move "
    try: win.addstr(0, 2, f" {title} "[:bw - 4], curses.A_BOLD)
    except curses.error: pass
    try: win.addstr(bh - 1, 2, hint[:bw - 4], curses.A_DIM)
    except curses.error: pass
    buf = initial or ""; cur = len(buf); scroll = 0; inner = max(1, bw - 3)
    pristine = True
    def draw():
        nonlocal scroll
        if cur < scroll: scroll = cur
        if cur > scroll + inner - 1: scroll = cur - inner + 1
        vis = buf[scroll:scroll + inner]
        attr = curses.A_REVERSE if pristine and buf else curses.A_NORMAL
        try:
            win.addstr(1, 1, vis.ljust(inner)[:inner], attr)
            win.move(1, 1 + max(0, cur - scroll))
        except curses.error: pass
        win.refresh()
    draw()
    while True:
        ch = win.getch()
        if ch in (10, 13, curses.KEY_ENTER): break
        if ch in (27,): buf = None; break
        if ch in (curses.KEY_BACKSPACE, 127, 8):
            if pristine: buf = ""; cur = 0; pristine = False
            elif cur > 0: buf = buf[:cur - 1] + buf[cur:]; cur -= 1
        elif ch == curses.KEY_DC:
            pristine = False
            if cur < len(buf): buf = buf[:cur] + buf[cur + 1:]
        elif ch == curses.KEY_LEFT: pristine = False; cur = max(0, cur - 1)
        elif ch == curses.KEY_RIGHT: pristine = False; cur = min(len(buf), cur + 1)
        elif ch in (curses.KEY_HOME, 1): pristine = False; cur = 0
        elif ch in (curses.KEY_END, 5): pristine = False; cur = len(buf)
        elif ch == curses.KEY_RESIZE: pass
        elif 32 <= ch < 127:
            if pristine: buf = ""; cur = 0; pristine = False
            if len(buf) < maxlen:
                buf = buf[:cur] + chr(ch) + buf[cur:]; cur += 1
        draw()
    del win; _dlg_end(stdscr)
    return buf

def pick_model(stdscr, current):
    models = discover_models()
    labels = []
    for m in models:
        parent = m.parent.name
        labels.append(f"{m.name}   [{parent}]")
    if not labels:
        return prompt(stdscr, "model path:", current)
    try: idx = next(i for i, m in enumerate(models) if str(m) == str(current) or m.name == Path(current).name)
    except StopIteration: idx = 0
    _dlg_begin(stdscr); curses.curs_set(0)
    h, w = stdscr.getmaxyx()
    bw = min(w - 4, max(56, max(len(s) for s in labels) + 6))
    vis = min(len(labels), max(3, h - 6)); bh = vis + 4
    win = curses.newwin(bh, bw, max(0, (h - bh) // 2), max(0, (w - bw) // 2))
    win.keypad(True)
    scroll = 0
    chosen = None
    while True:
        if idx < scroll: scroll = idx
        if idx >= scroll + vis: scroll = idx - vis + 1
        win.erase(); win.box()
        try:
            win.addstr(0, 2, " model  Enter select  e path  Esc cancel "[:bw - 4], curses.A_BOLD)
            win.addstr(bh - 1, 2, f" {idx + 1}/{len(labels)} "[:bw - 4], curses.A_DIM)
        except curses.error: pass
        for i in range(vis):
            li = scroll + i
            if li >= len(labels): break
            mark = ">" if li == idx else " "
            attr = curses.A_REVERSE if li == idx else curses.A_NORMAL
            try: win.addstr(1 + i, 1, f"{mark} {labels[li]}"[:bw - 2].ljust(bw - 2), attr)
            except curses.error: pass
        win.refresh()
        ch = win.getch()
        if ch in (27,): break
        if ch in (10, 13, curses.KEY_ENTER):
            chosen = str(models[idx]); break
        if ch in (curses.KEY_UP, ord("k")): idx = (idx - 1) % len(models)
        elif ch in (curses.KEY_DOWN, ord("j")): idx = (idx + 1) % len(models)
        elif ch in (ord("e"), ord("/")):
            del win; _dlg_end(stdscr)
            typed = prompt(stdscr, "model path:", str(models[idx]))
            return typed if typed else None
        elif ch == curses.KEY_RESIZE: pass
    del win; _dlg_end(stdscr)
    return chosen

def show_help(stdscr, h, w):
    lines = [
        "Tab or 1/2: Monitor <-> Launch     ? help     q quit",
        "Monitor charts: GPU util / decode tg / prefill / power / SSD",
        "Log: a follow   p pause   j/k/arrows/wheel scroll   PgUp/PgDn",
        "     g oldest   G newest (follow)   f filter   F clear filter",
        "     scroll up leaves follow; scroll back to the bottom resumes follow",
        "Launch: j/k or arrows move   Left/Right or -/+ edit   Enter dialog",
        "        L launch/restart   S stop   R reset   E export .sh",
        "        W save preset   O next preset   model Enter opens picker",
        "Any key closes this help",
    ]
    hw = min(78, w - 4); hh = min(h - 2, len(lines) + 2)
    win = curses.newwin(hh, hw, max(0, (h - hh) // 2), max(0, (w - hw) // 2))
    win.box()
    try: win.addstr(0, 2, " help ", curses.A_BOLD)
    except curses.error: pass
    for i, l in enumerate(lines[:hh - 2]):
        try: win.addstr(1 + i, 2, l[:hw - 4])
        except curses.error: pass
    win.refresh(); del win

def legend_for(view):
    if view == "monitor":
        return " Tab/2 Launch  ? help  q quit | a follow  p pause  j/k scroll  g/G  f/F filter "
    return " Tab/1 Monitor  ? help  q quit | j/k move  -/+ edit  Enter  L/S/R  E export  W/O preset "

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

def level_color(line):
    parts = line.split()
    lv = parts[0] if parts and parts[0] in ("W", "I", "E", "D") else ""
    if lv == "W": return curses.color_pair(2)
    if lv == "E": return curses.color_pair(3)
    if lv == "D": return curses.color_pair(6)
    if "gen " in line or "pre " in line or "PRE " in line or "DEC " in line: return curses.color_pair(4)
    if lv == "I": return curses.color_pair(1)
    return curses.A_NORMAL

def wput(win, y, x, s, attr=0):
    s = re.sub(r"[\x00-\x1f\x7f]", " ", s)
    hh, ww = win.getmaxyx()
    if 0 <= y < hh and 0 <= x < ww - 1:
        try: win.addstr(y, x, s[:ww - x - 1], attr)
        except curses.error: pass

def wclear(win, y, x, hh, ww):
    for r in range(y, y + hh): wput(win, r, x, " " * ww)

def wbox(win, y, x, hh, ww, title, color, bottom=None):
    if hh < 2 or ww < 4: return
    wh, wx = win.getmaxyx()
    if y + hh > wh or x + ww > wx: return
    wput(win, y, x, "┌" + "─" * (ww - 2) + "┐", curses.color_pair(color))
    wput(win, y + hh - 1, x, "└" + "─" * (ww - 2) + "┘", curses.color_pair(color))
    for r in range(y + 1, y + hh - 1):
        wput(win, r, x, "│", curses.color_pair(color)); wput(win, r, x + ww - 1, "│", curses.color_pair(color))
    wput(win, y, x + 2, f" {title} "[:ww - 4], curses.A_BOLD | curses.color_pair(color))
    if bottom: wput(win, y + hh - 1, x + 2, f" {bottom} "[:ww - 4], curses.color_pair(6))

def make_power_ramp():
    pairs = []
    for i in range(32):
        t = i / 31.0
        if t < 0.5: r, g, b = t * 2, 1.0, 0.0
        else: r, g, b = 1.0, 1.0 - (t - 0.5) * 2, 0.0
        ri, gi, bi = round(r * 5), round(g * 5), round(b * 5)
        pid = 8 + i
        try:
            curses.init_pair(pid, 16 + 36 * ri + 6 * gi + bi, -1); pairs.append(pid)
        except Exception:
            pairs.append(2 if t < 0.67 else 3)
    return pairs

def wbars(win, y, x, hh, ww, series, color, ramp=None):
    if hh < 4 or ww < 16: return
    r0, r1 = y + 1, y + hh - 2
    for rr in range(r0, r1 + 1):
        wput(win, rr, x + 1, " " * 6); wput(win, rr, x + 8, " " * max(0, ww - 9))
    if not series:
        wput(win, (r0 + r1) // 2, x + 9, "(no data yet)", curses.A_DIM); return
    lo, hi = min(series), max(series)
    if hi - lo < 1e-9: hi = lo + max(1.0, abs(lo) * 0.1)
    for lbl, rr in ((hi, r0), ((hi + lo) / 2, (r0 + r1) // 2), (lo, r1)):
        wput(win, rr, x + 1, f"{lbl:>6.1f}"[:6], curses.A_DIM)
    for rr in range(r0, r1 + 1): wput(win, rr, x + 7, "│", curses.A_DIM)
    pw = ww - 10; ph = r1 - r0
    nb = max(1, pw // 2)
    take = (series[:1] * max(0, nb - len(series)) + series)[-nb:]
    for b in range(nb):
        v = take[b]; hf = (v - lo) / (hi - lo) * ph
        full = int(hf); frac = hf - full; X = x + 8 + b * 2
        if ramp:
            vq = float(int(round(v))); t = max(0.0, min(1.0, (vq - lo) / (hi - lo)))
            attr = curses.color_pair(ramp[int(t * 31)])
        else:
            attr = curses.color_pair(color)
        for yy in range(r1 - full, r1 + 1):
            wput(win, yy, X, "█", attr)
        if frac > 0.02 and r1 - full - 1 >= r0:
            wput(win, r1 - full - 1, X, RAMP8[min(7, int(frac * 8))], attr)

def tui(stdscr):
    curses.curs_set(0); stdscr.nodelay(True); stdscr.keypad(True)
    try: curses.mousemask(curses.BUTTON4_PRESSED | curses.BUTTON5_PRESSED | curses.BUTTON1_PRESSED)
    except Exception: pass
    if curses.has_colors():
        curses.start_color(); curses.use_default_colors()
        for i, c in enumerate((curses.COLOR_GREEN, curses.COLOR_YELLOW, curses.COLOR_RED,
                               curses.COLOR_CYAN, curses.COLOR_MAGENTA, curses.COLOR_BLUE), 1):
            curses.init_pair(i, c, -1)
    ramp = make_power_ramp() if curses.has_colors() and curses.COLORS >= 256 else None
    t0 = time.time()
    view = "monitor"; reader = LogReader(); lines = deque(maxlen=4000)
    paused = False; follow = True; snapshot = []; scroll = 0; filt = ""
    params = default_params(fingerprint(server_pid()))
    sel = 0; lscroll = 0; status = "ready"; presets_i = -1; help_on = False
    launch_watch = None; gpu_extra = {}
    wins = {}; last_size = None; dirty_log = True; dirty_launch = True; last_view = None
    next_render = float(int(time.time()) + 1) + RENDER_OFFSET; last_sess = ""; overlay_dirty = False
    def invalidate():
        nonlocal last_size, dirty_log, dirty_launch, last_sess, overlay_dirty
        last_size = None; dirty_log = True; dirty_launch = True; last_sess = ""; overlay_dirty = True
    def build_wins(h, w):
        top = 4; sess_y = h - 3; H = sess_y - top
        lw = max(40, w - LOGW - 1) if view == "monitor" else PARAMW
        lx = lw + 1; rw = w - lx
        return {"head": curses.newwin(3, w, 0, 0), "left": curses.newwin(H, lw, top, 0),
                "right": curses.newwin(H, rw, top, lx), "sess": curses.newwin(3, w, sess_y, 0),
                "foot": curses.newwin(1, w, h - 1, 0)}
    while True:
        h, w = stdscr.getmaxyx()
        reap_children()
        lines.extend(reader.poll())
        st = json.loads(STATE.read_text()) if STATE.exists() else {}
        run = st.get("run", {}); g = dict(st.get("gpu", {}))
        pid = st.get("server_pid")
        if pid and proc_state(int(pid)) in (None, "Z"): pid = None
        pid = pid or server_pid()
        now = time.time(); tick_soon = now >= next_render
        if tick_soon or not gpu_extra:
            llama_mib, other_apps = gpu_procs()
            gpu_extra = {"llama_mib": llama_mib, "other_apps": other_apps}
        if g.get("vram_used") is not None:
            llama_mib = int(g.get("llama_mib") or gpu_extra.get("llama_mib") or 0)
            other_apps = int(gpu_extra.get("other_apps") or 0)
            g["llama_mib"] = llama_mib
            g["other_mib"] = max(int(g.get("other_mib") or 0), other_apps,
                                 max(0, int(g.get("vram_used") or 0) - llama_mib))
        oom = st.get("oom") or ((log_oom(st.get("log")) if not pid else None))
        oom_msg = oom_text(oom) if oom and not pid else None
        if launch_watch and not pid:
            status = oom_msg or "server exited during load"
            launch_watch = None; dirty_launch = True
        elif oom_msg and not status.startswith("OOM"):
            status = oom_msg; dirty_launch = True
        live = st.get("live", {}); hist = st.get("hist", {}); stats = st.get("stats", {})
        hr = st.get("cache_hit_rate"); pr = st.get("proc", {}); sy = st.get("sys", {})
        bus = st.get("bus", {}); srv = st.get("srv", {}); llm = dict(st.get("llm", {}))
        if not llm.get("bottleneck_detail"):
            _, llm["bottleneck_detail"] = bottleneck_of(g.get("util"), pr.get("cpu"), bus.get("tx"))
            llm.setdefault("bottleneck", llm["bottleneck_detail"].split(":")[0])
        if (h, w) != last_size or view != last_view:
            last_size = (h, w); last_view = view
            for win in wins.values():
                try: del win
                except Exception: pass
            stdscr.erase(); stdscr.refresh()
            if h < 24 or w < 100:
                stdscr.addstr(0, 0, "terminal too small (need >=100x24)"); stdscr.refresh()
                if stdscr.getch() in (ord("q"), ord("Q")): break
                time.sleep(0.3); continue
            wins = build_wins(h, w)
            dirty_log = True; dirty_launch = True
            next_render = float(int(time.time()) + 1) + RENDER_OFFSET; last_sess = ""
        if h < 24 or w < 100:
            if stdscr.getch() in (ord("q"), ord("Q")): break
            time.sleep(0.3); continue
        now = time.time(); tick = now >= next_render
        if tick: next_render += TICK
        wh = wins["head"]; wl = wins["left"]; wr = wins["right"]; ws = wins["sess"]; wf = wins["foot"]
        if tick:
            wput(wh, 0, 0, f" llm-watch v{__version__} {time.strftime('%H:%M:%S')}  [1/Tab]monitor [2]launch ?help q quit  tick={TICK:.0f}s off={RENDER_OFFSET}s".ljust(w - 1), curses.A_BOLD | curses.color_pair(4))
            wbox(wh, 1, 0, 2, w, f"{run.get('alias','-')}  pid={pid or '-'}  cmoe={run.get('cmoe')} cache={run.get('cache_mib')} gpuExp={run.get('gpu_expert_layers')} kv={run.get('kv')} ub={run.get('ubatch')}", 4)
            wput(wh, 2, 2, header_live_line(g, live, hr, llm, w).ljust(max(0, w - 4)))
            wh.refresh()
        if view == "monitor":
            if tick:
                Hl, Wl = wl.getmaxyx()
                top_h = max(10, int(Hl * 0.45)); bot_h = Hl - top_h
                cw = Wl // 3
                tops = [("util", 0, cw, hist.get("util", []), 1, f"GPU util {g.get('util','-')}%"),
                        ("tg", cw, cw, hist.get("tg", []), 1, f"decode tg {live.get('tg','-')}"),
                        ("pre", 2 * cw, Wl - 2 * cw, hist.get("prefill", []), 4, "prefill live")]
                for key, xx, ww, series, col, title in tops:
                    wbox(wl, 0, xx, top_h, ww, title, col)
                    wbars(wl, 0, xx, top_h, ww, series, col)
                bw = Wl // 3
                wbox(wl, top_h, 0, bot_h, bw, f"Power {g.get('watt','-')}W", 2)
                wbars(wl, top_h, 0, bot_h, bw, hist.get("watt", []), 2, ramp)
                wbox(wl, top_h, bw, bot_h, bw, f"SSD read {pr.get('ssd_r','-')} MB/s", 2)
                wbars(wl, top_h, bw, bot_h, bw, hist.get("ssd_r", []), 2)
                fx = 2 * bw; fw = Wl - fx
                wbox(wl, top_h, fx, bot_h, fw, "TOTALS / FACTOIDS", 5)
                wclear(wl, top_h + 1, fx + 1, bot_h - 2, fw - 2)
                dec = llm.get("decode", {}); pc = llm.get("prefill_cold", {}); pw = llm.get("prefill_warm", {})
                wput(wl, top_h + 1, fx + 2, f"IN {fmt(llm.get('in',0))}", curses.A_BOLD | curses.color_pair(4))
                wput(wl, top_h + 2, fx + 2, f"OUT {fmt(llm.get('gen',0))}", curses.A_BOLD | curses.color_pair(1))
                gy = top_h + 4
                facts = [
                    (f"{live.get('tg', 0):.1f}", "dec t/s live", 1), (f"{mean_of(pc):.0f}", "pre cold t/s", 4),
                    (f"{mean_of(pw):.0f}", "pre warm t/s", 4), (f"{(hr*100) if hr is not None else 0:.0f}%", "cache hit", 1),
                    (f"{llm.get('fill',0):.0f}%", "ctx fill", 4), (f"{llm.get('cold',0)}/{llm.get('warm',0)}", "cold/warm", 6),
                    (f"{llm.get('graphs','-')}", "graphs reused", 6), (f"{llm.get('reallocs','-')}", "reallocs", 2),
                    (f"{srv.get('processing','-')}", "queue", 5), (f"{pr.get('cpu','-')}%", "llama CPU", 2),
                    (f"{pr.get('ssd_r','-')}", "SSD r MB/s", 2), (f"{bus.get('tx','-')}", "PCIe tx MB/s", 2),
                    (f"{sy.get('avail','-')}", "RAM avail MiB", 6), (f"{sy.get('psi_io','-')}", "PSI io", 2),
                ]
                cols = 2; cwid = (fw - 4) // cols
                for i, (val, lab, col) in enumerate(facts):
                    r = gy + (i // cols) * 3; c = fx + 2 + (i % cols) * cwid
                    if r + 1 < top_h + bot_h - 1:
                        wput(wl, r, c, str(val)[:cwid - 1], curses.A_BOLD | curses.color_pair(col))
                        wput(wl, r + 1, c, lab[:cwid - 1], curses.A_DIM)
                wl.refresh()
            if tick or dirty_log:
                dirty_log = False
                Hr, Wr = wr.getmaxyx()
                src = snapshot if (paused or not follow) else list(lines)
                shown = [l for l in src if (not filt or filt in l)]
                visw = max(8, Wr - 2)
                visual = [(chunk, level_color(l)) for l in shown for chunk in wrap_log(l, visw)]
                inner = Hr - 2
                maxscroll = max(0, len(visual) - inner)
                scroll = min(scroll, maxscroll)
                if follow and not paused: scroll = 0
                mode = "PAUSED" if paused else ("FOLLOW" if follow else "SCROLL")
                title = f"log {Path(st.get('log') or '?').name} n={len(shown)} {mode}"
                if oom_msg: title += " OOM"
                wbox(wr, 0, 0, Hr, Wr, title, 3 if oom_msg else 4,
                     bottom="a follow  p pause  j/k scroll  g/G  f/F")
                end = len(visual) - scroll; start = max(0, end - inner)
                for i in range(inner):
                    li = start + i
                    if li < end:
                        l, attr = visual[li]
                    else:
                        l, attr = "", curses.A_NORMAL
                    wput(wr, 1 + i, 1, (l[:visw]).ljust(visw), attr)
                wr.refresh()
        else:
            if tick or dirty_launch:
                dirty_launch = False
                Hl, Wl = wl.getmaxyx(); Hr, Wr = wr.getmaxyx()
                wbox(wl, 0, 0, Hl, Wl, "PARAMS", 5, bottom="j/k move  -/+ edit  Enter dialog")
                vis = Hl - 3
                if sel < lscroll: lscroll = sel
                if sel >= lscroll + vis: lscroll = sel - vis + 1
                for i in range(vis):
                    fi = lscroll + i
                    if fi < len(FIELDS):
                        key, label, kind = FIELDS[fi][0], FIELDS[fi][1], FIELDS[fi][2]
                        val = params[key]
                        if kind == "model": val = Path(val).name
                        room = max(8, Wl - 20)
                        shown_val = str(val)
                        if len(shown_val) > room: shown_val = shown_val[:room - 1] + "…"
                        wput(wl, 1 + i, 1, f"{'>' if fi == sel else ' '}{label:<16}{shown_val}".ljust(Wl - 2), curses.A_REVERSE if fi == sel else curses.A_NORMAL)
                    else:
                        wput(wl, 1 + i, 1, " " * (Wl - 2))
                wbox(wr, 0, 0, Hr, Wr, "COMMAND / STATUS / LIVE / MEMORY", 5)
                cmd = shlex.join(build_argv(params)); yy = 1
                cmd_n = 2 if Hr < 30 else 5
                chunks = [cmd[i:i + Wr - 3] for i in range(0, len(cmd), max(1, Wr - 3))][:cmd_n]
                for ci in range(cmd_n):
                    wput(wr, yy, 1, (chunks[ci] if ci < len(chunks) else "").ljust(Wr - 3), curses.color_pair(6)); yy += 1
                st_attr = curses.color_pair(3) | curses.A_BOLD if oom_msg or str(status).startswith("OOM") else curses.color_pair(1)
                status_line = f"status: {status}   running pid: {pid or '-'}"
                status_chunks = wrap_log(status_line, max(8, Wr - 3))
                if Hr < 30: status_chunks = status_chunks[:2]
                for chunk in status_chunks:
                    if yy >= Hr - 1: break
                    wput(wr, yy, 1, chunk.ljust(Wr - 3), st_attr); yy += 1
                if oom_msg and oom_msg not in status_line and yy < Hr - 1:
                    for chunk in wrap_log(oom_msg, max(8, Wr - 3)):
                        if yy >= Hr - 1: break
                        wput(wr, yy, 1, chunk.ljust(Wr - 3), curses.A_BOLD | curses.color_pair(3)); yy += 1
                bn = llm.get("bottleneck_detail") or llm.get("bottleneck", "-")
                wput(wr, yy, 1, f"decode tg {live.get('tg','-')} t/s   {bn}".ljust(Wr - 3), curses.A_BOLD | curses.color_pair(1)); yy += 1
                chart_h = 5 if Hr < 30 else 7
                if yy + chart_h < Hr - 10:
                    wbars(wr, yy, 1, chart_h, Wr - 2, hist.get("tg", []), 1)
                    yy += chart_h
                wput(wr, yy, 1, f"IN {fmt(llm.get('in',0))}  OUT {fmt(llm.get('gen',0))}  ctx {llm.get('fill','-')}%  SSD r {pr.get('ssd_r','-')}  PCIe tx {bus.get('tx','-')}".ljust(Wr - 3), curses.color_pair(4)); yy += 1
                wput(wr, yy, 1, f"CPU {pr.get('cpu','-')}%  RAM avail {sy.get('avail','-')}MiB  PSI io {sy.get('psi_io','-')}".ljust(Wr - 3), curses.color_pair(6)); yy += 1
                est = estimate_launch(params, g, sy)
                title = "MEMORY ESTIMATE" + ("" if est["parsed"] else " (approx)")
                wput(wr, yy, 1, title.ljust(Wr - 3), curses.A_BOLD | curses.color_pair(5)); yy += 1
                if yy < Hr - 1 and Hr >= 28:
                    wput(wr, yy, 1, est["note"][:Wr - 3].ljust(Wr - 3), curses.A_DIM); yy += 1
                by_name = {r[0]: r for r in est["rows"]}
                summary_names = ["VRAM estimate", "other GPU apps", "GPU usable", "VRAM headroom",
                                 "GPU capacity", "GPU used now", "llama VRAM now", "RAM mapped", "RAM weights",
                                 "RAM available", "RAM headroom", "RAM note"]
                if Hr < 30:
                    summary_names = ["VRAM estimate", "other GPU apps", "GPU usable", "VRAM headroom"]
                    if not est["over"]:
                        summary_names += ["RAM mapped", "RAM weights", "RAM available", "RAM headroom"]
                summary = [by_name[n] for n in summary_names if n in by_name]
                detail = [r for r in est["rows"] if r[0] not in summary_names and r[0] not in ("GPU capacity", "GPU used now", "llama VRAM now")]
                def put_row(name, val, bad):
                    nonlocal yy
                    if yy >= Hr - 1: return
                    attr = curses.A_NORMAL
                    if bad and est["over"]: attr = curses.color_pair(3) | curses.A_BOLD
                    elif bad: attr = curses.color_pair(2) | curses.A_BOLD
                    num = f"{val:>8}"
                    wput(wr, yy, 1, f"{name:<16}{num}".ljust(Wr - 3), attr); yy += 1
                overflow_drawn = False
                overflow_msg = "VRAM OVERFLOW: estimate exceeds usable GPU memory" if Wr >= 56 else "VRAM OVERFLOW: usable GPU"
                tight_msg = f"VRAM TIGHT: headroom below {VRAM_MARGIN_MIB} MiB margin" if Wr >= 56 else "VRAM TIGHT: low headroom"
                for name, val, bad in summary:
                    put_row(name, val, bad)
                    if name == "VRAM headroom" and est["over"]:
                        for chunk in wrap_log(overflow_msg, max(8, Wr - 3)):
                            if yy >= Hr - 1: break
                            wput(wr, yy, 1, chunk.ljust(Wr - 3), curses.A_BOLD | curses.color_pair(3)); yy += 1
                        overflow_drawn = True
                    elif name == "VRAM headroom" and est.get("tight"):
                        for chunk in wrap_log(tight_msg, max(8, Wr - 3)):
                            if yy >= Hr - 1: break
                            wput(wr, yy, 1, chunk.ljust(Wr - 3), curses.A_BOLD | curses.color_pair(2)); yy += 1
                if est["over"] and not overflow_drawn:
                    for chunk in wrap_log(overflow_msg, max(8, Wr - 3)):
                        if yy >= Hr - 1: break
                        wput(wr, yy, 1, chunk.ljust(Wr - 3), curses.A_BOLD | curses.color_pair(3)); yy += 1
                if yy < Hr - 2:
                    wput(wr, yy, 1, f"{'item':<16}{'MiB':>8}".ljust(Wr - 3), curses.A_DIM); yy += 1
                    for name, val, bad in detail:
                        put_row(name, val, bad)
                yy += 1
                for l in ["L launch/restart   S stop   R reset   E export .sh",
                          "W save preset   O next preset   Enter on model opens picker"]:
                    if yy < Hr - 1: wput(wr, yy, 1, l.ljust(Wr - 3), curses.color_pair(6)); yy += 1
                while yy < Hr - 1:
                    wput(wr, yy, 1, " " * (Wr - 3)); yy += 1
                wl.refresh(); wr.refresh()
        if tick or overlay_dirty:
            dur = time.time() - t0
            alert_txt = ', '.join(st.get('alerts', [])) or 'none'
            sess = f"Session {int(dur//60)}:{int(dur%60):02d}   IN {fmt(stats.get('in_tokens',0))}  OUT {fmt(stats.get('gen_tokens',0))}   cold={stats.get('cold_n',0)} warm={stats.get('warm_n',0)}   decode {fstats(stats.get('decode',{}))}   alerts: {alert_txt}"
            if oom_msg:
                sess = f"{oom_msg}   {sess}"
                alert_txt = oom_msg
            wbox(ws, 0, 0, 3, w, "session", 6)
            wput(ws, 1, 2, sess.ljust(max(0, w - 4)),
                 curses.color_pair(3) if oom_msg or [a for a in st.get("alerts", []) if a != "cache_reuse_disabled"] else curses.A_DIM)
            ws.refresh()
            wput(wf, 0, 0, legend_for(view)[:w - 1].ljust(w - 1), curses.A_DIM); wf.refresh()
            last_sess = sess; overlay_dirty = False
        if help_on:
            show_help(stdscr, h, w)
        ch = stdscr.getch()
        if ch == -1:
            time.sleep(0.05); continue
        if help_on:
            help_on = False; invalidate(); continue
        if ch in (ord("q"), ord("Q")): break
        if ch == ord("?"): help_on = True; continue
        if ch == ord("1"): view = "monitor"; continue
        if ch == ord("2"): view = "launch"; continue
        if ch == 9: view = "launch" if view == "monitor" else "monitor"; continue
        if view == "monitor":
            Hr, Wr = wins["right"].getmaxyx(); inner = Hr - 2
            def doscroll(delta):
                nonlocal paused, follow, snapshot, scroll, dirty_log
                if follow and not paused:
                    follow = False; snapshot = list(lines)
                src = snapshot if (paused or not follow) else list(lines)
                shown = [l for l in src if (not filt or filt in l)]
                visw = max(8, wins["right"].getmaxyx()[1] - 2)
                visual = [w for l in shown for w in wrap_log(l, visw)]
                maxscroll = max(0, len(visual) - inner)
                scroll = max(0, min(maxscroll, scroll + delta)); dirty_log = True
                if scroll == 0 and not paused:
                    follow = True; snapshot = []
            if ch == curses.KEY_MOUSE:
                try:
                    _, mx, my, _, bs = curses.getmouse()
                    if bs & curses.BUTTON4_PRESSED: doscroll(3)
                    elif bs & curses.BUTTON5_PRESSED: doscroll(-3)
                except Exception: pass
            elif ch == ord("a"):
                paused = False; follow = True; snapshot = []; scroll = 0; dirty_log = True
            elif ch == ord("p"):
                paused = not paused; dirty_log = True
                if paused:
                    follow = False; snapshot = list(lines); scroll = 0
                else:
                    follow = True; snapshot = []; scroll = 0
            elif ch in (ord("j"), curses.KEY_DOWN): doscroll(1)
            elif ch in (ord("k"), curses.KEY_UP): doscroll(-1)
            elif ch == curses.KEY_NPAGE: doscroll(inner)
            elif ch == curses.KEY_PPAGE: doscroll(-inner)
            elif ch == ord("g"): doscroll(10 ** 9)
            elif ch == ord("G"):
                scroll = 0; dirty_log = True
                if not paused: follow = True; snapshot = []
            elif ch == ord("f"):
                v = prompt(stdscr, "filter substring:", filt)
                invalidate()
                if v is not None: filt = v; scroll = 0; dirty_log = True
            elif ch == ord("F"): filt = ""; scroll = 0; dirty_log = True
        else:
            dirty_launch = True
            key, label, kind = FIELDS[sel][0], FIELDS[sel][1], FIELDS[sel][2]
            if ch in (curses.KEY_UP, ord("k")): sel = (sel - 1) % len(FIELDS)
            elif ch in (curses.KEY_DOWN, ord("j")): sel = (sel + 1) % len(FIELDS)
            elif ch in (curses.KEY_LEFT, ord("-")):
                if kind == "int": params[key] = max(FIELDS[sel][4], params[key] - FIELDS[sel][3])
                elif kind == "float": params[key] = round(max(FIELDS[sel][4], params[key] - FIELDS[sel][3]), 3)
                elif kind == "select":
                    o = FIELDS[sel][3]; params[key] = o[(o.index(params[key]) - 1) % len(o)]
                elif kind == "model":
                    m = discover_models(); cur_m = Path(params[key])
                    params[key] = str(m[(m.index(cur_m) - 1) % len(m)]) if cur_m in m else str(m[0])
                    params["alias"] = Path(params[key]).parent.parent.name
            elif ch in (curses.KEY_RIGHT, ord("+"), ord(" ")):
                if kind == "bool":
                    params[key] = not params[key]
                    if key == "cmoe" and params[key]: params["exps_cpu"] = False
                    if key == "exps_cpu" and params[key]: params["cmoe"] = False
                elif kind == "select":
                    o = FIELDS[sel][3]; params[key] = o[(o.index(params[key]) + 1) % len(o)]
                elif kind == "model":
                    m = discover_models(); cur_m = Path(params[key])
                    params[key] = str(m[(m.index(cur_m) + 1) % len(m)]) if cur_m in m else str(m[0])
                    params["alias"] = Path(params[key]).parent.parent.name
                elif kind == "int": params[key] = min(FIELDS[sel][5], params[key] + FIELDS[sel][3])
                elif kind == "float": params[key] = round(min(FIELDS[sel][5], params[key] + FIELDS[sel][3]), 3)
            elif ch in (10, 13, curses.KEY_ENTER):
                if kind == "model":
                    v = pick_model(stdscr, params[key]); invalidate()
                    if v: params[key] = v; params["alias"] = Path(v).parent.parent.name
                elif kind in ("int", "float", "str"):
                    v = prompt(stdscr, f"{label}:", str(params[key])); invalidate()
                    if v:
                        try:
                            params[key] = int(v) if kind == "int" else (float(v) if kind == "float" else v)
                            if kind in ("int", "float"):
                                lo, hi = FIELDS[sel][4], FIELDS[sel][5]
                                params[key] = min(hi, max(lo, params[key]))
                                if kind == "float": params[key] = round(params[key], 3)
                        except Exception: status = f"bad value for {label}"
                elif kind == "bool":
                    params[key] = not params[key]
                    if key == "cmoe" and params[key]: params["exps_cpu"] = False
                    if key == "exps_cpu" and params[key]: params["cmoe"] = False
                elif kind == "select":
                    o = FIELDS[sel][3]; params[key] = o[(o.index(params[key]) + 1) % len(o)]
            elif ch == ord("L"):
                try:
                    newpid, argv = launch_server(params); launch_watch = newpid
                    status = f"launched pid={newpid}"
                except Exception as e: status = f"launch failed: {e}"
            elif ch == ord("S"): stop_server(); status = "stopped"
            elif ch == ord("R"): params = default_params(fingerprint(server_pid())); status = "reset to defaults"
            elif ch == ord("E"):
                ex = OUT / "launch-command.sh"
                ex.write_text("#!/usr/bin/env bash\n" + shlex.join(build_argv(params)) + "\n"); ex.chmod(0o755)
                status = f"exported {ex}"
            elif ch == ord("W"):
                name = prompt(stdscr, "preset name:", params["alias"]); invalidate()
                if name:
                    pr = json.loads(PRESETS.read_text()) if PRESETS.exists() else {}
                    pr[name] = params; PRESETS.write_text(json.dumps(pr, indent=1)); status = f"saved preset {name}"
            elif ch == ord("O"):
                pr = json.loads(PRESETS.read_text()) if PRESETS.exists() else {}
                if pr:
                    names = sorted(pr); presets_i = (presets_i + 1) % len(names)
                    params = dict(pr[names[presets_i]]); status = f"loaded preset {names[presets_i]}"
                else: status = "no presets saved"
        time.sleep(0.02)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--version", action="version", version=f"llm-watch {__version__}"); ap.add_argument("cmd", choices=["daemon", "tui", "report"]); ap.add_argument("--poll", type=float, default=POLL)
    a = ap.parse_args()
    if a.cmd == "daemon": daemon(a.poll)
    elif a.cmd == "report": report()
    else: curses.wrapper(tui)