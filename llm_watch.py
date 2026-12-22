#!/usr/bin/env python3
"""llm-watch v16: monitor = 3 charts top + (power + ssd + narrow sparse factoids) bottom + narrow log; gapped bars; normal IN/OUT; 1s phased no-erase. stdlib only."""
import os, sys, json, time, re, shlex, signal, subprocess, statistics, argparse, curses, urllib.request
from pathlib import Path
from collections import deque

__version__ = "0.1.0a1"

LLAMA = Path(os.environ.get("LLAMA_DIR", Path.home() / "llama.cpp"))
LOG_DIR = LLAMA / "logs"; OUT = LLAMA / "watch"; OUT.mkdir(exist_ok=True)
MODELS_DIR = LLAMA / "models"; SERVER_BIN = LLAMA / "build/bin/llama-server"
EVENTS = OUT / "events.jsonl"; STATE = OUT / "state.json"; PRESETS = OUT / "presets.json"
MAXH = 240; LOGW = 52; PARAMW = 60; TICK = 1.0; POLL = 1.0; RENDER_OFFSET = 0.5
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
    s = re.sub(r"slot \w+:\s*id\s+\d+\s*\|\s*task\s+(-?\d+)\s*\|", r"[\1]", s)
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
    return s.strip()

def server_pid():
    try:
        out = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split()
        return int(out[0]) if out else None
    except Exception: return None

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
                "pstate": ps, "pcie_gen": gen, "pcie_width": wid}
    except Exception: return {}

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
    if m: return {"type": "load", "model": m.group(1)}
    m = RE["ctx"].search(line)
    if m: cur["ctx"] = int(m.group(1)); return None
    if RE["reuse_dis"].search(line): cur["reuse_disabled"] = True; return {"type": "alert", "kind": "cache_reuse_disabled"}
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
            pr = proc_stats(pid, prev, dt) if pid else {}; prev.update({k: pr[k] for k in ("ticks", "rb", "wb") if k in pr})
            sy = sys_stats(); bus = pcie_bus()
            phase = cur.get("phase")
            tg_v = live.get("tg") if phase == "decode" else 0
            pre_v = cur.get("prefill_live") if phase == "prefill" else 0
            for k, v in (("tg", tg_v), ("prefill", pre_v),
                         ("watt", g.get("watt")), ("util", g.get("util")), ("temp", g.get("temp")), ("vram", g.get("vram_used")),
                         ("cpu", pr.get("cpu")), ("ssd_r", pr.get("ssd_r")), ("tx", bus.get("tx"))):
                if v is not None: rings[k].append(v); rings[k][:] = rings[k][-MAXH:]
            alerts = []
            if g.get("temp", 0) >= 80: alerts.append("gpu_hot")
            if g.get("reasons", "0x0") not in ("0x0", "0x0000000000000000", "0x400", "0x0000000000000400"): alerts.append("throttle:" + g["reasons"])
            if cur.get("reuse_disabled"): alerts.append("cache_reuse_disabled")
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
            cpu = pr.get("cpu", 0); util = g.get("util", 0); tx = bus.get("tx", 0)
            if util < 5 and cpu < 5: bn = "idle"
            elif tx > 400: bn = "PCIe-upload"
            elif cpu > 80 and util < 60: bn = "CPU-experts"
            elif util > 80: bn = "GPU"
            else: bn = "mixed"
            in_add = cur.get("ctx_base", 0) if phase == "prefill" and not prev_tok.get("pt") else 0
            gen_add = cur.get("gen_cur", 0) if phase == "decode" and not prev_tok.get("pd") else 0
            llm = {"ctx": ctx, "used": used, "fill": round(used / ctx * 100, 1) if ctx else 0,
                   "hit": hit, "graphs": cur.get("graphs"), "reallocs": cur.get("reallocs"),
                   "cold": stats["cold_n"], "warm": stats["warm_n"], "gen": int(prev_tok.get("pd") or stats["gen_tokens"]) + gen_add,
                   "in": int(prev_tok.get("pt") or stats["in_tokens"]) + in_add, "bottleneck": bn, "decode": stats["decode"],
                   "prefill_cold": stats["prefill_cold"], "prefill_warm": stats["prefill_warm"]}
            state = {"ts": now, "run": cur.get("run", {}), "gpu": g,
                     "live": {"task": live.get("task"), "tg": tg_v, "tg_3s": live.get("tg_3s") if phase == "decode" else 0},
                     "hist": rings, "stats": stats, "cache_hit_rate": hit, "progress": cur.get("progress"),
                     "alerts": alerts, "log": str(p) if p else None, "server_pid": pid,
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
    if not pid: return None
    try: os.kill(pid, signal.SIGTERM)
    except Exception: pass
    for _ in range(30):
        if not Path(f"/proc/{pid}").exists(): break
        time.sleep(0.2)
    if Path(f"/proc/{pid}").exists():
        try: os.kill(pid, signal.SIGKILL)
        except Exception: pass
    return pid

def launch_server(p):
    p = dict(p); p["alias"] = re.sub(r"[^A-Za-z0-9._-]", "_", p["alias"])[:64]
    stop_server()
    argv = build_argv(p)
    lf = open(LOG_DIR / (p["alias"] + ".log"), "ab")
    proc = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd=str(LLAMA))
    return proc.pid, argv

def prompt(stdscr, title, initial=""):
    curses.curs_set(1); stdscr.nodelay(False)
    h, w = stdscr.getmaxyx(); bw = min(64, w - 4)
    win = curses.newwin(3, bw, max(0, (h - 3) // 2), max(0, (w - bw) // 2)); win.box()
    win.addstr(0, 2, title[:bw - 4]); win.addstr(1, 1, initial[:bw - 3]); win.refresh()
    buf = initial
    while True:
        ch = win.getch()
        if ch in (10, 13): break
        if ch == 27: buf = None; break
        if ch in (curses.KEY_BACKSPACE, 127, 8): buf = buf[:-1]
        elif 32 <= ch < 127 and len(buf) < bw - 4: buf += chr(ch)
        win.addstr(1, 1, " " * (bw - 3)); win.addstr(1, 1, buf[:bw - 3]); win.refresh()
    del win; curses.curs_set(0); stdscr.nodelay(True)
    return buf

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
    paused = False; snapshot = []; scroll = 0; filt = ""
    params = default_params(fingerprint(server_pid()))
    sel = 0; lscroll = 0; status = "ready"; presets_i = -1; help_on = False
    wins = {}; last_size = None; dirty_log = True; dirty_launch = True; last_view = None
    next_render = float(int(time.time()) + 1) + RENDER_OFFSET; sig = {}; last_sess = ""
    def build_wins(h, w):
        top = 4; sess_y = h - 3; H = sess_y - top
        lw = max(40, w - LOGW - 1) if view == "monitor" else PARAMW
        lx = lw + 1; rw = w - lx
        return {"head": curses.newwin(3, w, 0, 0), "left": curses.newwin(H, lw, top, 0),
                "right": curses.newwin(H, rw, top, lx), "sess": curses.newwin(3, w, sess_y, 0),
                "foot": curses.newwin(1, w, h - 1, 0)}
    def chart_sig(series, ww):
        return (len(series), round(series[-1], 2) if series else None,
                round(min(series), 1) if series else None, round(max(series), 1) if series else None, ww)
    while True:
        h, w = stdscr.getmaxyx()
        lines.extend(reader.poll())
        st = json.loads(STATE.read_text()) if STATE.exists() else {}
        run = st.get("run", {}); pid = st.get("server_pid"); g = st.get("gpu", {})
        live = st.get("live", {}); hist = st.get("hist", {}); stats = st.get("stats", {})
        hr = st.get("cache_hit_rate"); pr = st.get("proc", {}); sy = st.get("sys", {})
        bus = st.get("bus", {}); srv = st.get("srv", {}); llm = st.get("llm", {})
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
            next_render = float(int(time.time()) + 1) + RENDER_OFFSET; sig = {}; last_sess = ""
        if h < 24 or w < 100:
            if stdscr.getch() in (ord("q"), ord("Q")): break
            time.sleep(0.3); continue
        now = time.time(); tick = now >= next_render
        if tick: next_render += TICK
        wh = wins["head"]; wl = wins["left"]; wr = wins["right"]; ws = wins["sess"]; wf = wins["foot"]
        if tick:
            wput(wh, 0, 0, f" llm-watch v{__version__} {time.strftime('%H:%M:%S')}  [1/Tab]monitor [2]launch ?help q quit  tick={TICK:.0f}s off={RENDER_OFFSET}s".ljust(w - 1), curses.A_BOLD | curses.color_pair(4))
            wbox(wh, 1, 0, 2, w, f"{run.get('alias','-')}  pid={pid or '-'}  cmoe={run.get('cmoe')} cache={run.get('cache_mib')} gpuExp={run.get('gpu_expert_layers')} kv={run.get('kv')} ub={run.get('ubatch')}", 4)
            m = (f"VRAM {g.get('vram_used','-')}/{g.get('vram_total','-')}MiB | tg {live.get('tg','-')} t/s (3s {live.get('tg_3s','-')}) | "
                 f"power {g.get('watt','-')}W | temp {g.get('temp','-')}C | util {g.get('util','-')}% | hit {(hr*100) if hr is not None else '-'}% | bottleneck {llm.get('bottleneck','-')}")
            wput(wh, 2, 2, m.ljust(max(0, w - 4)))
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
                    s2 = chart_sig(series, ww)
                    if sig.get(key) != s2:
                        sig[key] = s2
                        wbox(wl, 0, xx, top_h, ww, title, col)
                        wbars(wl, 0, xx, top_h, ww, series, col)
                bw = Wl // 3
                s2 = chart_sig(hist.get("watt", []), bw)
                if sig.get("watt") != s2:
                    sig["watt"] = s2
                    wbox(wl, top_h, 0, bot_h, bw, f"Power {g.get('watt','-')}W", 2)
                    wbars(wl, top_h, 0, bot_h, bw, hist.get("watt", []), 2, ramp)
                s2 = chart_sig(hist.get("ssd_r", []), bw)
                if sig.get("ssd") != s2:
                    sig["ssd"] = s2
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
                src = snapshot if paused else list(lines)
                shown = [l for l in src if (not filt or filt in l)]
                inner = Hr - 2
                maxscroll = max(0, len(shown) - inner)
                scroll = min(scroll, maxscroll)
                mode = "PAUSED" if paused else ("FOLLOW" if scroll == 0 else "SCROLL")
                wbox(wr, 0, 0, Hr, Wr, f"log {Path(st.get('log') or '?').name} n={len(shown)} {mode}", 4, bottom="a p j/k g/G f F")
                end = len(shown) - scroll; start = max(0, end - inner)
                for i in range(inner):
                    li = start + i
                    l = shown[li] if li < end else ""
                    wput(wr, 1 + i, 1, (l[:Wr - 2]).ljust(Wr - 2), level_color(l) if l else curses.A_NORMAL)
                wr.refresh()
        else:
            if tick or dirty_launch:
                dirty_launch = False
                Hl, Wl = wl.getmaxyx(); Hr, Wr = wr.getmaxyx()
                wbox(wl, 0, 0, Hl, Wl, "PARAMS", 5, bottom="up/dn l/r ent spc")
                vis = Hl - 3
                if sel < lscroll: lscroll = sel
                if sel >= lscroll + vis: lscroll = sel - vis + 1
                for i in range(vis):
                    fi = lscroll + i
                    if fi < len(FIELDS):
                        key, label, kind = FIELDS[fi][0], FIELDS[fi][1], FIELDS[fi][2]
                        val = params[key]
                        if kind == "model": val = Path(val).name
                        wput(wl, 1 + i, 1, f"{'>' if fi == sel else ' '}{label:<16}{str(val):<14}".ljust(Wl - 2), curses.A_REVERSE if fi == sel else curses.A_NORMAL)
                    else:
                        wput(wl, 1 + i, 1, " " * (Wl - 2))
                wbox(wr, 0, 0, Hr, Wr, "COMMAND / STATUS / LIVE", 5)
                cmd = shlex.join(build_argv(params)); yy = 1
                chunks = [cmd[i:i + Wr - 3] for i in range(0, len(cmd), Wr - 3)][:6]
                for ci in range(6):
                    wput(wr, yy, 1, (chunks[ci] if ci < len(chunks) else "").ljust(Wr - 3), curses.color_pair(6)); yy += 1
                yy += 1
                wput(wr, yy, 1, f"status: {status}   running pid: {pid or '-'}".ljust(Wr - 3), curses.color_pair(1)); yy += 2
                wput(wr, yy, 1, f"decode tg {live.get('tg','-')} t/s   bottleneck {llm.get('bottleneck','-')}".ljust(Wr - 3), curses.A_BOLD | curses.color_pair(1)); yy += 1
                s1 = chart_sig(hist.get("tg", []), Wr - 2)
                if tick and sig.get("ltg") != s1:
                    sig["ltg"] = s1; wbars(wr, yy, 1, 8, Wr - 2, hist.get("tg", []), 1)
                yy += 8
                wput(wr, yy, 1, f"IN {fmt(llm.get('in',0))}  OUT {fmt(llm.get('gen',0))}  ctx {llm.get('fill','-')}%  SSD r {pr.get('ssd_r','-')}  PCIe tx {bus.get('tx','-')}".ljust(Wr - 3), curses.color_pair(4)); yy += 1
                wput(wr, yy, 1, f"CPU {pr.get('cpu','-')}%  RAM avail {sy.get('avail','-')}MiB  PSI io {sy.get('psi_io','-')}".ljust(Wr - 3), curses.color_pair(6)); yy += 2
                for l in ["L=launch/restart  S=stop  R=reset", "E=export .sh  W=save preset  O=load preset"]:
                    if yy < Hr - 1: wput(wr, yy, 1, l.ljust(Wr - 3), curses.color_pair(6)); yy += 1
                wl.refresh(); wr.refresh()
        if tick:
            dur = time.time() - t0
            sess = f"Session {int(dur//60)}:{int(dur%60):02d}   IN {fmt(stats.get('in_tokens',0))}  OUT {fmt(stats.get('gen_tokens',0))}   cold={stats.get('cold_n',0)} warm={stats.get('warm_n',0)}   decode {fstats(stats.get('decode',{}))}   alerts: {', '.join(st.get('alerts',[])) or 'none'}"
            if sess != last_sess:
                last_sess = sess
                wbox(ws, 0, 0, 3, w, "session", 6)
                wput(ws, 1, 2, sess.ljust(max(0, w - 4)),
                     curses.color_pair(3) if [a for a in st.get("alerts", []) if a != "cache_reuse_disabled"] else curses.A_DIM)
                ws.refresh()
                wput(wf, 0, 0, f" view={view}   Tab=switch   q=quit".ljust(w - 1), curses.A_DIM); wf.refresh()
        if help_on:
            hw = min(78, w - 4); hh = 13
            win = curses.newwin(hh, hw, max(0, (h - hh) // 2), max(0, (w - hw) // 2)); win.box()
            win.addstr(0, 2, " help ", curses.A_BOLD)
            for i, l in enumerate(["Tab or 1/2: monitor <-> launch",
                                   "top: util / decode tg / prefill (3 charts)",
                                   "bottom: Power + SSD read + narrow TOTALS/FACTOIDS",
                                   "IN/OUT normal bold numbers; factoids 2-col, spaced",
                                   "bars: 1col + 1col gap (no merging)",
                                   "logs: a follow, p pause, j/k/wheel scroll, g/G ends, f filter, F clear",
                                   "launch: L relaunch, S stop, R reset, E export, W/O presets",
                                   "q quit, ? close help"]):
                win.addstr(1 + i, 2, l[:hw - 4])
            win.refresh(); del win
        ch = stdscr.getch()
        if ch == -1:
            time.sleep(0.05); continue
        if help_on:
            help_on = False; continue
        if ch in (ord("q"), ord("Q")): break
        if ch == ord("?"): help_on = True; continue
        if ch == ord("1"): view = "monitor"; continue
        if ch == ord("2"): view = "launch"; continue
        if ch == 9: view = "launch" if view == "monitor" else "monitor"; continue
        if view == "monitor":
            Hr, Wr = wins["right"].getmaxyx(); inner = Hr - 2
            def doscroll(delta):
                nonlocal paused, snapshot, scroll, dirty_log
                if not paused:
                    paused = True; snapshot = list(lines)
                shown = [l for l in snapshot if (not filt or filt in l)]
                maxscroll = max(0, len(shown) - inner)
                scroll = max(0, min(maxscroll, scroll + delta)); dirty_log = True
            if ch == curses.KEY_MOUSE:
                try:
                    _, mx, my, _, bs = curses.getmouse()
                    if bs & curses.BUTTON4_PRESSED: doscroll(3)
                    elif bs & curses.BUTTON5_PRESSED: doscroll(-3)
                except Exception: pass
            elif ch == ord("a"): paused = False; scroll = 0; dirty_log = True
            elif ch == ord("p"):
                paused = not paused; scroll = 0; dirty_log = True
                if paused: snapshot = list(lines)
            elif ch in (ord("j"), curses.KEY_DOWN): doscroll(1)
            elif ch in (ord("k"), curses.KEY_UP): doscroll(-1)
            elif ch == curses.KEY_NPAGE: doscroll(inner)
            elif ch == curses.KEY_PPAGE: doscroll(-inner)
            elif ch == ord("g"): doscroll(10 ** 9)
            elif ch == ord("G"): scroll = 0; dirty_log = True
            elif ch == ord("f"):
                v = prompt(stdscr, "filter substring:", filt)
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
            elif ch in (10, 13):
                if kind == "model":
                    v = prompt(stdscr, "model path:", params[key])
                    if v: params[key] = v; params["alias"] = Path(v).parent.parent.name
                elif kind in ("int", "float", "str"):
                    v = prompt(stdscr, f"{label}:", str(params[key]))
                    if v:
                        try: params[key] = int(v) if kind == "int" else (float(v) if kind == "float" else v)
                        except Exception: status = f"bad value for {label}"
            elif ch == ord("L"):
                try:
                    newpid, argv = launch_server(params); status = f"launched pid={newpid}"
                except Exception as e: status = f"launch failed: {e}"
            elif ch == ord("S"): stop_server(); status = "stopped"
            elif ch == ord("R"): params = default_params(fingerprint(server_pid())); status = "reset to defaults"
            elif ch == ord("E"):
                ex = OUT / "launch-command.sh"
                ex.write_text("#!/usr/bin/env bash\n" + shlex.join(build_argv(params)) + "\n"); ex.chmod(0o755)
                status = f"exported {ex}"
            elif ch == ord("W"):
                name = prompt(stdscr, "preset name:", params["alias"])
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