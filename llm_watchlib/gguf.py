"""GGUF header parsing and model discovery."""
import re
import struct
from pathlib import Path

from llm_watchlib.paths import MODELS_DIR, _GGUF_CACHE

def discover_models():
    ms = sorted(MODELS_DIR.glob("*/*/*.gguf")) + sorted(MODELS_DIR.glob("*/*.gguf"))
    seen = []
    for m in ms:
        if "dflash" in m.name.lower(): continue
        if m.name.endswith("00001-of-00002.gguf") or "-of-" not in m.name:
            if m not in seen: seen.append(m)
    return seen or [Path("/nonexistent.gguf")]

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
