"""VRAM estimate, calibration, fit, and last-good profile."""
import json
import re
import time
from pathlib import Path

from llm_watchlib import paths
from llm_watchlib.gguf import discover_models, inspect_model
from llm_watchlib.launch import find_draft, spec_on
from llm_watchlib.paths import MODELS_DIR, VRAM_MARGIN_MIB, KV_BPE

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
    draft_bytes = 0
    if spec_on(p):
        draft = p.get("draft") or find_draft()
        try: draft_bytes = Path(draft).stat().st_size
        except Exception: draft_bytes = 411 * 1024 * 1024
        draft_bytes += 128 * 1024 * 1024
    vram = weights_gpu + kv_bytes + idx_bytes + ssm_bytes + cache_bytes + compute + overhead + draft_bytes
    ram = weights_cpu + (0 if p.get("load_mode") == "mmap" else weights_cpu)
    def mib(b): return int(round(b / 1024 / 1024))
    raw_mib = mib(vram)
    calib_delta = 0
    calib_src = "raw"
    hit = load_calib().get(profile_key(p))
    if isinstance(hit, dict) and isinstance(hit.get("delta"), (int, float)):
        calib_delta = int(round(hit["delta"]))
        calib_src = "calibrated"
        vram = max(0, vram + calib_delta * 1024 * 1024)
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
        ("draft", mib(draft_bytes), False),
        ("KV cache", mib(kv_bytes), False),
        ("idx / SSM", mib(idx_bytes + ssm_bytes), False),
        ("MoE cache", mib(cache_bytes), False),
        ("compute+CUDA", mib(compute + overhead), False),
        ("VRAM estimate", mib(vram), False),
        ("raw estimate", raw_mib, False),
        ("calib delta", calib_delta if calib_src == "calibrated" else "-", False),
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
        rows[7] = ("VRAM estimate", mib(vram), over)
        rows[12] = ("GPU usable", usable, over)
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
    spec = p.get("spec") or "off"
    note = (f"ctx {ctx} x parallel {parallel} x {p.get('kv_k')}/{p.get('kv_v')} x {n_kv_layers} KV layers"
            f" | ngl {ngl} gpuExp {gpu_exp} cmoe {cmoe} spec {spec} | margin {VRAM_MARGIN_MIB} MiB | {calib_src}")
    live_now = gpu.get("llama_mib")
    vs_live = "-"
    if live_now:
        vs_live = f"{mib(vram)} vs {int(live_now)}  delta {int(live_now) - mib(vram)}"
    rows.append(("est vs live", vs_live, False))
    return {"rows": rows, "over": over, "tight": tight, "note": note, "parsed": bool(info),
            "vram_mib": mib(vram), "raw_mib": raw_mib, "usable": usable, "calib": calib_src,
            "arch": (info or {}).get("arch") or "?"}

def bottleneck_advice(tag, params, gpu=None, sy=None):
    gpu = gpu or {}; sy = sy or {}
    tag = tag or ""
    if tag.startswith("idle") or tag.startswith("mixed"):
        return None
    if tag.startswith("CPU-experts"):
        trial = dict(params); trial["gpu_expert_layers"] = int(trial.get("gpu_expert_layers") or 0) + 1
        if not estimate_launch(trial, gpu, sy).get("over"):
            return {"text": f"+1 gpuExp -> {trial['gpu_expert_layers']}", "params": trial}
        trial = dict(params); trial["cmoe"] = True; trial["exps_cpu"] = False
        if not estimate_launch(trial, gpu, sy).get("over"):
            return {"text": "enable -cmoe", "params": trial}
        return {"text": "CPU-experts: no safe VRAM step", "params": None}
    if tag.startswith("PCIe-upload"):
        ge = int(params.get("gpu_expert_layers") or 0)
        if ge > 0:
            trial = dict(params); trial["gpu_expert_layers"] = ge - 1
            return {"text": f"-1 gpuExp -> {ge - 1}", "params": trial}
        if params.get("cmoe") and int(params.get("cache_mib") or 0) > 0:
            trial = dict(params); trial["cache_mib"] = max(0, int(params.get("cache_mib") or 0) - 100)
            return {"text": f"cache {params.get('cache_mib')}->{trial['cache_mib']}", "params": trial}
        return {"text": "PCIe-upload: lower gpuExp or cache", "params": None}
    if tag.startswith("GPU"):
        fill = 0
        return {"text": "GPU-bound: cut ctx/ubatch only if fill or queue is high", "params": None}
    return None

def profile_key(p):
    model = Path(str(p.get("model") or "")).name
    return "|".join(str(x) for x in (
        model, p.get("gpu_expert_layers"), int(bool(p.get("cmoe"))), p.get("ctx"),
        p.get("ubatch"), p.get("kv_k"), p.get("ngl"), p.get("spec") or "off", p.get("spec_n") or 0))

def load_calib():
    try: return json.loads(paths.CALIB.read_text()) if paths.CALIB.exists() else {}
    except Exception: return {}

def save_calib(key, delta, live, raw):
    data = load_calib()
    data[key] = {"delta": int(delta), "live": int(live), "raw": int(raw), "ts": time.time()}
    tmp = paths.CALIB.with_suffix(".tmp"); tmp.write_text(json.dumps(data, indent=1)); tmp.replace(paths.CALIB)

def save_last_good(p, live_mib=None):
    rec = {"ts": time.time(), "params": dict(p), "live_mib": live_mib}
    tmp = paths.LAST_GOOD.with_suffix(".tmp"); tmp.write_text(json.dumps(rec, indent=1)); tmp.replace(paths.LAST_GOOD)

def load_last_good():
    try:
        rec = json.loads(paths.LAST_GOOD.read_text()) if paths.LAST_GOOD.exists() else None
        return rec if isinstance(rec, dict) and rec.get("params") else None
    except Exception:
        return None

def last_good_label(p):
    name = Path(str((p or {}).get("model") or "?")).name
    if "IQ4" in name: short = "IQ4_XS" if "IQ4_XS" in name else "IQ4"
    elif "Q4_K_XL" in name: short = "Q4_K_XL"
    else: short = name[:18]
    return f"last good: {short} gpuExp {p.get('gpu_expert_layers')} ubatch {p.get('ubatch')}"

def family_models(model):
    p = Path(str(model)); root = p.parent.parent if p.parent != MODELS_DIR else p.parent
    found = []
    for m in discover_models():
        mroot = m.parent.parent if m.parent != MODELS_DIR else m.parent
        if mroot == root and m != p: found.append(m)
    found.sort(key=lambda m: m.stat().st_size)
    return found

def _fits(p, gpu, sy):
    return not estimate_launch(p, gpu, sy).get("over")

def fit_params(params, gpu=None, sy=None):
    gpu = gpu or {}; sy = sy or {}
    cur = dict(params)
    est0 = estimate_launch(cur, gpu, sy)
    if not est0.get("over"):
        return {"already": True, "ok": True, "params": cur, "est": est0, "est0": est0, "changes": []}
    cand = dict(cur); changes = []
    def step_ok(note):
        changes.append(note)
        if _fits(cand, gpu, sy):
            return {"already": False, "ok": True, "params": dict(cand), "est": estimate_launch(cand, gpu, sy),
                    "est0": est0, "changes": list(changes)}
        return None
    for ge in range(int(cand.get("gpu_expert_layers") or 0) - 1, -1, -1):
        prev = cand["gpu_expert_layers"]; cand["gpu_expert_layers"] = ge
        hit = step_ok(f"gpuExp {prev}->{ge}")
        if hit: return hit
    ub = int(cand.get("ubatch") or 512)
    while ub - 256 >= 128:
        prev = ub; ub -= 256; cand["ubatch"] = ub
        hit = step_ok(f"ubatch {prev}->{ub}")
        if hit: return hit
    ctx = int(cand.get("ctx") or 2048)
    while ctx - 4096 >= 2048:
        prev = ctx; ctx -= 4096; cand["ctx"] = ctx
        hit = step_ok(f"ctx {prev}->{ctx}")
        if hit: return hit
    for m in family_models(params.get("model")):
        trial = dict(params); trial["model"] = str(m)
        trial["alias"] = m.parent.parent.name
        if _fits(trial, gpu, sy):
            return {"already": False, "ok": True, "params": trial, "est": estimate_launch(trial, gpu, sy),
                    "est0": est0, "changes": [f"model {Path(params.get('model')).name}->{m.name}"]}
        trial = dict(cand); trial["model"] = str(m); trial["alias"] = m.parent.parent.name
        if _fits(trial, gpu, sy):
            changes.append(f"model {Path(params.get('model')).name}->{m.name}")
            return {"already": False, "ok": True, "params": trial, "est": estimate_launch(trial, gpu, sy),
                    "est0": est0, "changes": list(changes)}
    return {"already": False, "ok": False, "params": cand, "est": estimate_launch(cand, gpu, sy),
            "est0": est0, "changes": changes}
