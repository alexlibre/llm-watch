"""Telemetry daemon loop."""
import json
import re
import time

from llm_watchlib.estimate import estimate_launch, profile_key, save_calib, save_last_good
from llm_watchlib.launch import params_from_fp
from llm_watchlib.logparse import log_oom, newest_log, parse, strip
from llm_watchlib.paths import EVENTS, MAXH, POLL, STATE, __version__
from llm_watchlib.telemetry import (bottleneck_of, fingerprint, gpu, gpu_procs, http_json,
                                    http_text, pcie_bus, proc_stats, server_pid, sys_stats)

def new_stats():
    mk = lambda nb: {"n": 0, "sum": 0.0, "min": float("inf"), "max": 0.0, "hist": [0]*nb}
    return {"decode": mk(7), "prefill_cold": mk(7), "prefill_warm": mk(7),
            "cold_n": 0, "warm_n": 0, "sim_hist": [0, 0, 0], "gen_tokens": 0, "in_tokens": 0}

def bump(d, val, buckets):
    d["n"] += 1; d["sum"] += val; d["min"] = min(d["min"], val); d["max"] = max(d["max"], val)
    for i, (lo, hi) in enumerate(zip(buckets, buckets[1:])):
        if lo <= val < hi: d["hist"][i] += 1; break

def honest_prefill_tps(phase, log_tps, processed, start_processed, t0, now, hold=0):
    """Live prefill t/s from the server log, else tokens/elapsed. Never slot delta/1s."""
    if phase != "prefill":
        return 0
    if log_tps:
        return float(log_tps)
    if t0 and now > t0 and isinstance(processed, int) and isinstance(start_processed, int):
        elapsed = now - t0
        done = processed - start_processed
        # llama-server prints progress after 3s; before that a 1s ubatch jump is not a rate
        if elapsed >= 3 and done > 0:
            return round(done / elapsed, 1)
    return hold or 0

def daemon(poll=POLL):
    cur = {"tasks": {}, "live": {}}; pending = {}
    rings = {k: [] for k in ("tg", "prefill", "watt", "util", "temp", "vram", "cpu", "ssd_r", "tx")}
    stats = new_stats(); sims = []; run_key = None
    path = newest_log(); fh = open(path) if path else None; ino = path.stat().st_ino if path else None
    seed = True
    if fh: fh.seek(max(0, path.stat().st_size - 300000))
    last_pid = None; next_poll = float(int(time.time()) + 1); prev = {}; prev_t = time.time()
    stable_since = None; calibrated_key = None
    prev_tok = {}; port = 8080
    prefill_t0 = None; prefill_p0 = None; prefill_hold = 0
    while True:
        p = newest_log()
        if p and (fh is None or p.stat().st_ino != ino or p.stat().st_size < (fh.tell() if fh else 0)):
            if fh: fh.close()
            fh = open(p); ino = p.stat().st_ino; fh.seek(0)
            cur = {"tasks": {}, "live": {}, "run": cur.get("run", {})}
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
            if pid:
                cur["run"] = fingerprint(pid); cur["run"]["pid"] = pid
            else:
                cur["run"] = {}
            if pid != last_pid:
                changed = last_pid is not None
                last_pid = pid; prev = {}
                key = json.dumps(cur.get("run", {}), sort_keys=True)
                if changed and key != run_key: stats = new_stats(); rings = {k: [] for k in rings}; sims = []
                run_key = key
            g = gpu(); live = cur.get("live", {})
            llama_mib, other_mib, gpu_others = gpu_procs()
            if g:
                g["llama_mib"] = llama_mib
                # graphics apps are in memory.used but not always in compute-apps
                used = g.get("vram_used") or 0
                g["other_mib"] = max(other_mib, max(0, used - llama_mib))
                g["others"] = gpu_others
            pr = proc_stats(pid, prev, dt) if pid else {}; prev.update({k: pr[k] for k in ("ticks", "rb", "wb") if k in pr})
            sy = sys_stats(); bus = pcie_bus()
            llama_now = (g or {}).get("llama_mib") or 0
            run_now = cur.get("run") or {}
            if pid and llama_now and run_now.get("model_path") and not (cur.get("oom") or log_oom(p)):
                if stable_since is None: stable_since = now
                key = profile_key(params_from_fp(run_now))
                if now - stable_since >= 5 and calibrated_key != key:
                    raw = estimate_launch(params_from_fp(run_now), {"vram_total": (g or {}).get("vram_total"),
                                                                    "other_mib": (g or {}).get("other_mib")}, sy)
                    # calibrate against the raw estimate, not an already corrected one
                    raw_mib = raw.get("raw_mib") or raw.get("vram_mib")
                    if raw_mib:
                        save_calib(key, int(llama_now) - int(raw_mib), llama_now, raw_mib)
                        save_last_good(params_from_fp(run_now), llama_now)
                        calibrated_key = key
            else:
                stable_since = None
            srv = {}
            slots = http_json(port, "/slots")
            slot0 = slots[0] if isinstance(slots, list) and slots else {}
            if isinstance(slots, list):
                srv["processing"] = sum(1 for s in slots if s.get("is_processing")); srv["slots"] = len(slots)
            processed = slot0.get("n_prompt_tokens_processed")
            decoded = None
            nxt = slot0.get("next_token")
            if isinstance(nxt, list) and nxt:
                decoded = nxt[0].get("n_decoded")
            if isinstance(decoded, int) and prev_tok.get("slot_dec") is not None and dt > 0:
                dlt = decoded - prev_tok["slot_dec"]
                if dlt > 0: srv["pred_tps"] = round(dlt / dt, 1)
            if processed is not None: prev_tok["slot_pre"] = processed
            if decoded is not None: prev_tok["slot_dec"] = decoded
            mt = http_text(port, "/metrics")
            if mt:
                def mv(name):
                    m = re.search(rf'^llamacpp:{name}\s+([\d.e+]+)', mt, re.M)
                    return float(m.group(1)) if m else None
                pt = mv("prompt_tokens_total")
                pd = mv("predicted_tokens_total")
                if pd is None: pd = mv("tokens_predicted_total")
                if pd is not None and prev_tok.get("pd") is not None and dt > 0 and not srv.get("pred_tps"):
                    srv["pred_tps"] = round((pd - prev_tok["pd"]) / dt, 1)
                prev_tok["pt"], prev_tok["pd"] = pt, pd
                m = re.search(r'^llamacpp:requests_processing\s+(\d+)', mt, re.M)
                if m: srv["processing"] = int(m.group(1))
            phase = cur.get("phase")
            tg_v = live.get("tg") if phase == "decode" else 0
            if not tg_v and phase == "decode":
                tg_v = srv.get("pred_tps") or 0
            if cur.pop("prefill_begin", None) or (phase == "prefill" and prefill_t0 is None):
                prefill_t0 = now; prefill_p0 = processed if isinstance(processed, int) else 0; prefill_hold = 0
            if phase != "prefill":
                prefill_t0 = None; prefill_p0 = None; prefill_hold = 0
            pre_v = honest_prefill_tps(phase, cur.get("prefill_live"), processed, prefill_p0, prefill_t0, now, prefill_hold)
            if phase == "prefill" and pre_v:
                prefill_hold = pre_v
                srv["prompt_tps"] = pre_v
            if phase == "decode" and not tg_v and cur.get("live", {}).get("tg"):
                tg_v = cur["live"]["tg"]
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
                   "prefill_cold": stats["prefill_cold"], "prefill_warm": stats["prefill_warm"],
                   "phase": phase or "idle", "task": live.get("task"),
                   "req_gen": cur.get("gen_cur") or 0, "req_in": cur.get("ctx_base") or 0,
                   "prefill_last": cur.get("prefill_last"),
                   "draft_acc": cur.get("draft_acc"), "draft_mean": cur.get("draft_mean")}
            state = {"ts": now, "version": __version__, "run": cur.get("run", {}), "gpu": g,
                     "live": {"task": live.get("task"), "tg": tg_v, "tg_3s": live.get("tg_3s") if phase == "decode" else 0},
                     "hist": rings, "stats": stats, "cache_hit_rate": hit, "progress": cur.get("progress"),
                     "alerts": alerts, "oom": oom if (oom and not pid) else None,
                     "log": str(p) if p else None, "server_pid": pid,
                     "proc": pr, "sys": sy, "bus": bus, "srv": srv, "llm": llm}
            tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(state)); tmp.replace(STATE)
        time.sleep(0.05)
