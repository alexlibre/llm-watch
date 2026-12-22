"""Launch parameters, argv, start/stop, and launch journal."""
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

from llm_watchlib import paths
from llm_watchlib.gguf import discover_models
from llm_watchlib.paths import DEFAULT_DRAFT, DRAFTS, LLAMA, LOG_DIR, SERVER_BIN
from llm_watchlib.telemetry import proc_state, reap_children, server_pid

def find_draft():
    if DEFAULT_DRAFT.exists(): return str(DEFAULT_DRAFT)
    if DRAFTS.is_dir():
        hits = sorted(p for p in DRAFTS.glob("*.gguf") if "dflash" in p.name.lower())
        if hits: return str(hits[0])
    return ""

def spec_on(p):
    return str((p or {}).get("spec") or "off") == "dflash2"

def params_from_fp(fp):
    p = default_params()
    if not fp: return p
    if fp.get("model_path") and fp["model_path"] != "?": p["model"] = fp["model_path"]
    if fp.get("alias") and fp["alias"] != "?": p["alias"] = fp["alias"]
    for src, dst in (("ngl", "ngl"), ("gpu_expert_layers", "gpu_expert_layers"), ("cache_mib", "cache_mib"),
                     ("ctx", "ctx"), ("ubatch", "ubatch"), ("parallel", "parallel"), ("batch", "batch"),
                     ("cache_reuse", "cache_reuse"), ("port", "port"),
                     ("spec_n", "spec_n"), ("spec_pmin", "spec_pmin")):
        if src in fp and fp[src] is not None: p[dst] = fp[src]
    if fp.get("kv") and fp["kv"] != "?": p["kv_k"] = fp["kv"]
    if fp.get("kv_v") and fp["kv_v"] != "?": p["kv_v"] = fp["kv_v"]
    if fp.get("fa") and fp["fa"] != "?": p["fa"] = fp["fa"]
    if fp.get("load_mode") and fp["load_mode"] != "?": p["load_mode"] = fp["load_mode"]
    if "cmoe" in fp: p["cmoe"] = bool(fp.get("cmoe"))
    if "exps_cpu" in fp: p["exps_cpu"] = bool(fp.get("exps_cpu"))
    if "lazy" in fp: p["lazy"] = bool(fp.get("lazy"))
    p["spec"] = fp.get("spec") if fp.get("spec") in ("off", "dflash2") else "off"
    if fp.get("draft"): p["draft"] = fp["draft"]
    elif p["spec"] == "off" and not p.get("draft"): p["draft"] = find_draft()
    return p

def params_diff(params, fp):
    if not fp or not fp.get("alias"): return []
    live = params_from_fp(fp)
    keys = ("model", "ngl", "gpu_expert_layers", "exps_cpu", "cmoe", "cache_mib", "ctx",
            "kv_k", "kv_v", "batch", "ubatch", "parallel", "fa", "load_mode", "lazy",
            "cache_reuse", "port", "spec", "draft", "spec_n", "spec_pmin")
    diff = []
    for k in keys:
        a, b = params.get(k), live.get(k)
        if k in ("model", "draft"):
            a, b = Path(str(a or "")).name, Path(str(b or "")).name
        if a != b: diff.append(k)
    return diff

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
 ("parallel", "parallel", "int", 1, 1, 8),
 ("fa", "flash-attn", "select", ["on", "off", "auto"]),
 ("load_mode", "load-mode", "select", ["mmap", "none"]), ("lazy", "lazy-mode", "bool"),
 ("cache_reuse", "cache-reuse", "int", 64, 0, 4096),
 ("threads", "threads", "int", 1, 1, 32), ("threads_batch", "threads-batch", "int", 1, 1, 32),
 ("spec", "speculative", "select", ["off", "dflash2"]),
 ("draft", "draft model", "str"),
 ("spec_n", "spec-draft-n-max", "int", 1, 1, 16),
 ("spec_pmin", "spec-draft-p-min", "float", 0.05, 0.0, 1.0),
 ("_sampling", "SAMPLING", "sep"),
 ("n_predict", "n predict", "int", 1024, 256, 65536),
 ("temp", "temp", "float", 0.05, 0.0, 2.0), ("top_p", "top-p", "float", 0.05, 0.0, 1.0),
 ("top_k", "top-k", "int", 1, 0, 100), ("min_p", "min-p", "float", 0.05, 0.0, 1.0),
 ("port", "port", "int", 1, 1024, 65535),
]

def next_field(sel, delta):
    n = len(FIELDS)
    for _ in range(n):
        sel = (sel + delta) % n
        if FIELDS[sel][2] != "sep": return sel
    return sel

def log_launch(rec):
    with open(paths.LAUNCHES, "a") as f: f.write(json.dumps(rec) + "\n")

def load_launches():
    if not paths.LAUNCHES.exists(): return []
    out = []
    for line in paths.LAUNCHES.read_text().splitlines():
        if not line.strip(): continue
        try: out.append(json.loads(line))
        except Exception: continue
    return out

def default_params(fp=None):
    model = str(discover_models()[0])
    p = {"model": model, "alias": Path(model).parent.parent.name, "ngl": 99, "gpu_expert_layers": 6,
         "exps_cpu": True, "cmoe": False, "cache_mib": 1200, "cache_share": 0.5, "ctx": 86016,
         "kv_k": "q8_0", "kv_v": "q8_0", "batch": 2048, "ubatch": 1024, "threads": 8, "threads_batch": 16,
         "parallel": 1, "fa": "on", "load_mode": "mmap", "lazy": True, "cache_reuse": 256,
         "n_predict": 16384, "temp": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "port": 8080,
         "host": "127.0.0.1", "spec": "dflash2" if find_draft() else "off",
         "draft": find_draft(), "spec_n": 4, "spec_pmin": 0.0}
    if fp:
        for k in ("ctx", "ubatch", "cache_mib"):
            if fp.get(k): p[k] = fp[k]
        if fp.get("kv"): p["kv_k"] = p["kv_v"] = fp["kv"]
        if fp.get("gpu_expert_layers") is not None: p["gpu_expert_layers"] = fp["gpu_expert_layers"]
        p["cmoe"] = bool(fp.get("cmoe")); p["exps_cpu"] = bool(fp.get("exps_cpu"))
        if fp.get("alias") and fp["alias"] != "?": p["alias"] = fp["alias"]
        p["spec"] = fp.get("spec") if fp.get("spec") in ("off", "dflash2") else "off"
        if fp.get("draft"): p["draft"] = fp["draft"]
        if fp.get("spec_n") is not None: p["spec_n"] = fp["spec_n"]
        if fp.get("spec_pmin") is not None: p["spec_pmin"] = fp["spec_pmin"]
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
    if spec_on(p):
        draft = p.get("draft") or find_draft()
        a += ["-md", draft, "--spec-type", "draft-dflash2",
              "--spec-draft-n-max", str(int(p.get("spec_n") or 4)),
              "--spec-draft-p-min", str(p.get("spec_pmin") if p.get("spec_pmin") is not None else 0),
              "--spec-draft-ngl", "99"]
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
    if spec_on(p):
        draft = p.get("draft") or find_draft()
        if not draft or not Path(draft).is_file():
            raise FileNotFoundError(f"DFlash2 draft not found: {draft or DEFAULT_DRAFT}")
        p["draft"] = draft
    stop_server()
    argv = build_argv(p)
    lf = open(LOG_DIR / (p["alias"] + ".log"), "ab")
    proc = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd=str(LLAMA))
    return proc.pid, argv
