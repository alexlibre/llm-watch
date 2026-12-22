"""Completed-task and launch reports."""
import json
import statistics
from pathlib import Path

from llm_watchlib.launch import load_launches
from llm_watchlib.paths import EVENTS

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
    launches = load_launches()
    if launches:
        print()
        print(f"{'launch':<8}{'model':<28}{'gpuExp':<7}{'ctx':<8}{'ub':<6}{'est':<7}{'live':<7}{'outcome'}")
        by = {}
        for rec in launches:
            by.setdefault(rec.get("id"), {}).update(rec)
        for rec in by.values():
            p = rec.get("params") or {}
            print(f"{str(rec.get('id') or '-'):<8}{Path(str(p.get('model') or '?')).name[:27]:<28}"
                  f"{str(p.get('gpu_expert_layers')):<7}{str(p.get('ctx')):<8}{str(p.get('ubatch')):<6}"
                  f"{str(rec.get('estimate') or '-'):<7}{str(rec.get('live_mib') or '-'):<7}{rec.get('event') or '-'}")

def fstats(d):
    if not d or d["n"] == 0: return "n=0"
    return f"n={d['n']} mean={d['sum']/d['n']:.1f} min={d['min']:.1f} max={d['max']:.1f}"

def mean_of(d):
    return d["sum"] / d["n"] if d and d["n"] else 0.0

def fmt(n):
    return f"{int(n):,}".replace(",", " ")
