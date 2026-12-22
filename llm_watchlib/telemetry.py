"""Process, GPU, HTTP, and bottleneck telemetry."""
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from llm_watchlib.paths import CLK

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

def fingerprint(pid):
    if not pid: return {}
    try: args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    except Exception: return {}
    a = " ".join(args)
    g = lambda pat: (re.search(pat, a).group(1) if re.search(pat, a) else None)
    blk = re.search(r"blk\\\.\(([\d|]+)\)", a)
    ub = re.findall(r"--ubatch-size (\d+)", a); kv = re.findall(r"--cache-type-k (\w+)", a)
    kvv = re.findall(r"--cache-type-v (\w+)", a)
    model_path = g(r"--model (\S+)") or "?"
    lazy = g(r"--lazy-mode (\w+)")
    def arg_after(*flags):
        for i, tok in enumerate(args[:-1]):
            if tok in flags: return args[i + 1]
        return None
    spec_type = arg_after("--spec-type") or "none"
    spec = "dflash2" if "draft-dflash2" in str(spec_type).split(",") else "off"
    draft = arg_after("-md", "--spec-draft-model", "--model-draft") or ""
    nmax = arg_after("--spec-draft-n-max")
    pmin = arg_after("--spec-draft-p-min", "--draft-p-min")
    try: spec_n = int(nmax) if nmax is not None else 4
    except Exception: spec_n = 4
    try: spec_pmin = float(pmin) if pmin is not None else 0.0
    except Exception: spec_pmin = 0.0
    return {"alias": g(r"--alias (\S+)") or "?", "model": model_path.split("/")[-1],
            "model_path": model_path, "cmoe": "-cmoe" in args,
            "cache_mib": int(g(r"--moe-cache-mib (\d+)") or 0),
            "gpu_expert_layers": len(blk.group(1).split("|")) if blk else 0,
            "exps_cpu": "exps=CPU" in a, "ubatch": int(ub[-1]) if ub else 0,
            "ctx": int(g(r"--ctx-size (\d+)") or 0), "kv": kv[-1] if kv else "?",
            "kv_v": kvv[-1] if kvv else (kv[-1] if kv else "?"),
            "ngl": int(g(r"--n-gpu-layers (\d+)") or 0),
            "parallel": int(g(r"--parallel (\d+)") or 1),
            "batch": int(g(r"--batch-size (\d+)") or 0),
            "fa": g(r"--flash-attn (\w+)") or "?",
            "load_mode": g(r"--load-mode (\w+)") or "?",
            "lazy": lazy != "off" if lazy else True,
            "cache_reuse": int(g(r"--cache-reuse (\d+)") or 0),
            "port": int(g(r"--port (\d+)") or 0),
            "spec": spec, "draft": draft, "spec_n": spec_n, "spec_pmin": spec_pmin}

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
    others = []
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
            else:
                other += mem
                others.append((Path(parts[1]).name, mem))
    except Exception:
        pass
    others.sort(key=lambda x: -x[1])
    return llama, other, others[:3]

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
    llama = g.get("llama_mib"); other = g.get("other_mib")
    split = ""
    if llama is not None or other is not None:
        split = f" | llama {llama if llama is not None else '-'} other {other if other is not None else '-'}"
    core = (f"VRAM {g.get('vram_used', '-')}/{g.get('vram_total', '-')}MiB{split} | "
            f"tg {tg} t/s (3s {tg3})"
            + (f" | acc {llm.get('draft_acc') * 100:.0f}%" if isinstance(llm.get("draft_acc"), (int, float)) else "")
            + f" | power {g.get('watt', '-')}W | "
            f"temp {g.get('temp', '-')}C | util {g.get('util', '-')}% | hit {hit}")
    detail = llm.get("bottleneck_detail") or llm.get("bottleneck") or "-"
    tag = llm.get("bottleneck") or "-"
    room = max(0, width - 4)
    candidates = [
        f"{core} | {detail}",
        (f"VRAM {g.get('vram_used', '-')}/{g.get('vram_total', '-')}{split} | "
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
