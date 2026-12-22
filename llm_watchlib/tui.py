"""Curses TUI."""
import curses
import json
import re
import shlex
import time
from collections import deque
from pathlib import Path

from llm_watchlib.estimate import (bottleneck_advice, estimate_launch, fit_params, last_good_label,
                                   load_last_good)
from llm_watchlib.gguf import discover_models
from llm_watchlib.launch import (FIELDS, build_argv, default_params, launch_server, load_launches,
                                 log_launch, next_field, params_diff, params_from_fp, stop_server)
from llm_watchlib.logparse import LogReader, compact, log_oom, oom_text, wrap_log
from llm_watchlib.paths import (LOGW, OUT, PARAMW, POLL, PRESETS, RENDER_OFFSET, RAMP8, STATE,
                                TICK, VRAM_MARGIN_MIB, __version__)
from llm_watchlib.report import fmt, fstats, mean_of
from llm_watchlib.telemetry import (bottleneck_of, fingerprint, gpu_procs, header_live_line,
                                    proc_state, reap_children, server_pid)

def _dlg_begin(stdscr):
    curses.curs_set(1); stdscr.nodelay(False)

def _dlg_end(stdscr):
    curses.curs_set(0); stdscr.nodelay(True)

def choose_lines(stdscr, title, lines):
    _dlg_begin(stdscr); curses.curs_set(0)
    h, w = stdscr.getmaxyx()
    bw = min(w - 4, max(48, max([len(title)] + [len(x) for x in lines]) + 6))
    bh = min(h - 2, len(lines) + 4)
    win = curses.newwin(bh, bw, max(0, (h - bh) // 2), max(0, (w - bw) // 2))
    win.keypad(True); win.box()
    try:
        win.addstr(0, 2, f" {title} "[:bw - 4], curses.A_BOLD)
        for i, line in enumerate(lines[:bh - 3]):
            win.addstr(1 + i, 2, line[:bw - 4])
        win.addstr(bh - 1, 2, " Enter apply   Esc cancel "[:bw - 4], curses.A_DIM)
    except curses.error: pass
    win.refresh()
    ok = False
    while True:
        ch = win.getch()
        if ch in (10, 13, curses.KEY_ENTER): ok = True; break
        if ch in (27, ord("n"), ord("N"), ord("q")): break
    del win; _dlg_end(stdscr)
    return ok

def confirm(stdscr, title):
    _dlg_begin(stdscr); curses.curs_set(0)
    h, w = stdscr.getmaxyx()
    bw = min(w - 4, max(36, len(title) + 8)); bh = 4
    win = curses.newwin(bh, bw, max(0, (h - bh) // 2), max(0, (w - bw) // 2))
    win.keypad(True); win.box()
    try:
        win.addstr(0, 2, f" {title} "[:bw - 4], curses.A_BOLD)
        win.addstr(1, 2, "y confirm    n / Esc cancel"[:bw - 4])
        win.addstr(bh - 1, 2, " y / n "[:bw - 4], curses.A_DIM)
    except curses.error: pass
    win.refresh()
    ok = False
    while True:
        ch = win.getch()
        if ch in (ord("y"), ord("Y")): ok = True; break
        if ch in (ord("n"), ord("N"), 27, 10, 13): break
    del win; _dlg_end(stdscr)
    return ok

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
        "        L launch/restart (asks confirm)   S stop (asks confirm)   R reset   C pull cmdline",
        "        F fit VRAM   A apply last good   B apply advice   V full argv   E export .sh",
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
    return " Tab/1 Monitor  ? help  q quit | j/k  -/+  L/S  F fit  A last  B advice  V argv "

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
    _fp0 = fingerprint(server_pid())
    params = params_from_fp(_fp0) if _fp0 else default_params()
    sel = 0; lscroll = 0; status = "ready"; presets_i = -1; help_on = False
    launch_watch = None; launch_pending = None; gpu_extra = {}; oom_hinted = False
    cmd_expanded = False; prev_usable = None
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
        run = dict(st.get("run") or {}); g = dict(st.get("gpu", {}))
        pid = st.get("server_pid")
        if pid and proc_state(int(pid)) in (None, "Z"): pid = None
        pid = pid or server_pid()
        if pid and not run.get("alias"):
            run = fingerprint(pid); run["pid"] = pid
        now = time.time(); tick_soon = now >= next_render
        if tick_soon or not gpu_extra:
            llama_mib, other_apps, gpu_others = gpu_procs()
            gpu_extra = {"llama_mib": llama_mib, "other_apps": other_apps, "others": gpu_others}
        if g.get("vram_used") is not None:
            llama_mib = int(g.get("llama_mib") or gpu_extra.get("llama_mib") or 0)
            other_apps = int(gpu_extra.get("other_apps") or 0)
            g["llama_mib"] = llama_mib
            g["other_mib"] = max(int(g.get("other_mib") or 0), other_apps,
                                 max(0, int(g.get("vram_used") or 0) - llama_mib))
            if gpu_extra.get("others"): g["others"] = gpu_extra.get("others")
            usable_now = None
            if g.get("vram_total") is not None:
                usable_now = int(g["vram_total"]) - int(g.get("other_mib") or 0)
            if prev_usable is not None and usable_now is not None and usable_now < prev_usable:
                if estimate_launch(params, g, st.get("sys") or {}).get("over"):
                    status = f"usable dropped: other GPU apps {int(g.get('other_mib') or 0)} MiB"
                    dirty_launch = True
            if usable_now is not None: prev_usable = usable_now
        oom = st.get("oom") or ((log_oom(st.get("log")) if not pid else None))
        oom_msg = oom_text(oom) if oom and not pid else None
        if launch_watch and pid and int(g.get("llama_mib") or 0) > 0 and launch_pending:
            log_launch({"ts": time.time(), "id": launch_pending.get("id"), "event": "ok",
                        "params": launch_pending.get("params"), "estimate": launch_pending.get("estimate"),
                        "usable": launch_pending.get("usable"), "other_mib": g.get("other_mib"),
                        "live_mib": int(g.get("llama_mib") or 0)})
            launch_pending = None; launch_watch = None
        if launch_watch and not pid:
            status = oom_msg or "server exited during load"
            if launch_pending:
                log_launch({"ts": time.time(), "id": launch_pending.get("id"), "event": "oom",
                            "params": launch_pending.get("params"), "estimate": launch_pending.get("estimate"),
                            "usable": launch_pending.get("usable"), "other_mib": g.get("other_mib"),
                            "oom": status})
                launch_pending = None
            launch_watch = None; dirty_launch = True; oom_hinted = False
        elif oom_msg and not status.startswith("OOM"):
            status = oom_msg; dirty_launch = True; oom_hinted = False
        if oom_msg and not pid and not oom_hinted:
            lg = load_last_good()
            hint = last_good_label(lg["params"]) + "   A apply" if lg else "no last good   F fit"
            status = f"{oom_msg}   {hint}"; dirty_launch = True; oom_hinted = True
        if pid:
            oom_hinted = False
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
            for win in wins.values():
                try: win.erase()
                except Exception: pass
            next_render = float(int(time.time()) + 1) + RENDER_OFFSET; last_sess = ""
        if h < 24 or w < 100:
            if stdscr.getch() in (ord("q"), ord("Q")): break
            time.sleep(0.3); continue
        now = time.time(); tick = now >= next_render
        if tick: next_render += TICK
        wh = wins["head"]; wl = wins["left"]; wr = wins["right"]; ws = wins["sess"]; wf = wins["foot"]
        if tick:
            dver = st.get("version") or "?"
            vmismatch = dver != __version__
            head = f" llm-watch v{__version__} {time.strftime('%H:%M:%S')}  [1/Tab]monitor [2]launch ?help q quit  tick={TICK:.0f}s off={RENDER_OFFSET}s"
            if vmismatch: head += f"  daemon v{dver} mismatch"
            wput(wh, 0, 0, head.ljust(w - 1), curses.A_BOLD | curses.color_pair(3 if vmismatch else 4))
            if pid and not run.get("alias"):
                run_title = f"run: unknown  pid={pid}"
            else:
                model = run.get("model") or "-"
                if len(str(model)) > 28: model = str(model)[:27] + "…"
                run_title = (f"{run.get('alias','-')}  {model}  pid={pid or '-'}  "
                             f"cmoe={run.get('cmoe')} cache={run.get('cache_mib')} gpuExp={run.get('gpu_expert_layers')} "
                             f"ctx={run.get('ctx')} kv={run.get('kv')} ub={run.get('ubatch')} "
                             f"spec={run.get('spec') or 'off'}")
            wbox(wh, 1, 0, 2, w, run_title, 4)
            wput(wh, 2, 2, header_live_line(g, live, hr, llm, w).ljust(max(0, w - 4)))
            wh.refresh()
        if view == "monitor":
            if tick:
                wl.erase(); wr.erase()
                Hl, Wl = wl.getmaxyx()
                top_h = max(10, int(Hl * 0.45)); bot_h = Hl - top_h
                cw = Wl // 3
                tops = [("util", 0, cw, hist.get("util", []), 1, f"GPU util {g.get('util','-')}%"),
                        ("tg", cw, cw, hist.get("tg", []), 1, f"decode tg {live.get('tg','-')}"),
                        ("pre", 2 * cw, Wl - 2 * cw, hist.get("prefill", []), 4,
                         (f"prefill live {hist.get('prefill', [0])[-1]}" if (llm.get("phase") == "prefill")
                          else (f"prefill last {llm.get('prefill_last'):.0f} t/s" if llm.get("prefill_last") else "prefill live")))]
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
                phase = llm.get("phase") or "idle"
                task_id = llm.get("task")
                facts = [
                    (f"{task_id if task_id is not None else '-'}", "req task", 5), (phase, "req phase", 4),
                    (f"{live.get('tg', 0):.1f}", "req tg t/s", 1),
                    (f"{llm.get('req_in', 0)}/{llm.get('req_gen', 0)}", "req in/out", 4),
                    (f"{mean_of(llm.get('decode', {})):.0f}", "dec t/s mean", 1), (f"{mean_of(pc):.0f}", "pre cold t/s", 4),
                    (f"{mean_of(pw):.0f}", "pre warm t/s", 4), (f"{(hr*100) if hr is not None else 0:.0f}%", "cache hit", 1),
                    (f"{llm.get('draft_acc') * 100:.0f}%" if isinstance(llm.get("draft_acc"), (int, float)) else "-", "draft acc", 5),
                    (f"{llm.get('fill',0):.0f}%", "ctx fill", 4), (f"{llm.get('cold',0)}/{llm.get('warm',0)}", "cold/warm", 6),
                    (f"{llm.get('graphs','-')}", "graphs reused", 6), (f"{llm.get('reallocs','-')}", "reallocs", 2),
                    (f"{srv.get('processing','-')}", "queue", 5), (f"{pr.get('cpu','-')}%", "llama CPU", 2),
                    (f"{pr.get('ssd_r','-')}", "SSD r MB/s", 2), (f"{bus.get('tx','-')}", "PCIe tx MB/s", 2),
                    (f"{sy.get('avail','-')}", "RAM avail MiB", 6), (f"{sy.get('psi_io','-')}", "PSI io", 2),
                ]
                cols = 2 if fw >= 28 else 1; cwid = max(8, (fw - 4) // cols)
                compact = bot_h < 16
                short = {"req tg t/s": "req tg", "req in/out": "req tok", "dec t/s mean": "dec mean",
                         "pre cold t/s": "pre cold", "pre warm t/s": "pre warm", "graphs reused": "graphs",
                         "SSD r MB/s": "SSD r", "PCIe tx MB/s": "PCIe tx", "RAM avail MiB": "RAM MiB",
                         "req task": "task", "req phase": "phase", "llama CPU": "CPU", "cache hit": "hit",
                         "draft acc": "acc"}
                if compact and phase == "idle":
                    facts[1] = ("idle", "phase", 4)
                step = 1 if compact else 3
                for i, (val, lab, col) in enumerate(facts):
                    r = gy + (i // cols) * step; c = fx + 2 + (i % cols) * cwid
                    shown_lab = short.get(lab, lab) if (compact or cwid < 16) else lab
                    room = max(1, cwid - 1)
                    if compact:
                        if r < top_h + bot_h - 1:
                            cell = f"{shown_lab} {val}"
                            if len(cell) > room: cell = str(val)
                            wput(wl, r, c, cell[:room].ljust(room))
                    elif r + 1 < top_h + bot_h - 1:
                        wput(wl, r, c, str(val)[:room].ljust(room), curses.A_BOLD | curses.color_pair(col))
                        wput(wl, r + 1, c, shown_lab[:room].ljust(room), curses.A_DIM)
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
                wl.erase(); wr.erase(); wl.redrawwin(); wr.redrawwin()
                Hl, Wl = wl.getmaxyx(); Hr, Wr = wr.getmaxyx()
                wbox(wl, 0, 0, Hl, Wl, "PARAMS", 5, bottom="j/k move  -/+ edit  Enter dialog")
                legend_h = 4 if Hl >= len(FIELDS) + 7 else 0
                vis = Hl - 3 - legend_h
                if sel < lscroll: lscroll = sel
                if sel >= lscroll + vis: lscroll = sel - vis + 1
                for i in range(vis):
                    fi = lscroll + i
                    if fi < len(FIELDS):
                        key, label, kind = FIELDS[fi][0], FIELDS[fi][1], FIELDS[fi][2]
                        if kind == "sep":
                            try: wl.hline(1 + i, 1, " ", max(0, Wl - 2))
                            except curses.error: pass
                            wput(wl, 1 + i, 1, f" {label} ", curses.A_DIM | curses.color_pair(5))
                            continue
                        val = params[key]
                        if kind == "model": val = Path(val).name
                        room = max(8, Wl - 24)
                        shown_val = str(val)
                        if len(shown_val) > room: shown_val = shown_val[:room - 1] + "…"
                        wput(wl, 1 + i, 1, f"{'>' if fi == sel else ' '}{label:<20}{shown_val}".ljust(Wl - 2), curses.A_REVERSE if fi == sel else curses.A_NORMAL)
                    else:
                        wput(wl, 1 + i, 1, " " * (Wl - 2))
                if legend_h:
                    ly = 1 + vis
                    for i in range(legend_h):
                        try: wl.hline(ly + i, 1, " ", max(0, Wl - 2))
                        except curses.error: pass
                    for i, line in enumerate(("VRAM: model gpuExp ctx kv ubatch cmoe",
                                              "L launch/restart  S stop  F fit  A last",
                                              "B apply advice   V full argv")):
                        if ly + i < Hl - 1:
                            wput(wl, ly + i, 1, line[:max(0, Wl - 2)], curses.A_DIM)
                wbox(wr, 0, 0, Hr, Wr, "COMMAND / STATUS / LIVE / MEMORY", 5)
                yy = 1
                short_cmd = (f"{Path(params['model']).name}  gpuExp {params['gpu_expert_layers']}  "
                             f"ctx {params['ctx']}  ub {params['ubatch']}  kv {params['kv_k']}  ngl {params['ngl']}"
                             f"  spec {params.get('spec') or 'off'}")
                wput(wr, yy, 1, short_cmd[:Wr - 3].ljust(Wr - 3), curses.color_pair(6)); yy += 1
                if cmd_expanded:
                    cmd = shlex.join(build_argv(params))
                    cmd_n = 2 if Hr < 30 else 4
                    chunks = [cmd[i:i + Wr - 3] for i in range(0, len(cmd), max(1, Wr - 3))][:cmd_n]
                    for chunk in chunks:
                        if yy >= Hr - 1: break
                        wput(wr, yy, 1, chunk.ljust(Wr - 3), curses.color_pair(6)); yy += 1
                else:
                    wput(wr, yy, 1, "V expands full argv".ljust(Wr - 3), curses.A_DIM); yy += 1
                st_attr = curses.color_pair(3) | curses.A_BOLD if oom_msg or str(status).startswith("OOM") else curses.color_pair(1)
                diff = params_diff(params, run) if pid else []
                match_txt = f"params differ: {' '.join(diff)}" if diff else (f"params match pid {pid}" if pid else "no server")
                if diff and pid:
                    match_txt += "  live VRAM is for pid, not draft"
                status_line = f"status: {status}   running pid: {pid or '-'}   {match_txt}"
                status_chunks = wrap_log(status_line, max(8, Wr - 3))
                if Hr < 30: status_chunks = status_chunks[:2]
                for chunk in status_chunks:
                    if yy >= Hr - 1: break
                    wput(wr, yy, 1, chunk.ljust(Wr - 3), st_attr); yy += 1
                if oom_msg and oom_msg not in status_line and yy < Hr - 1:
                    for chunk in wrap_log(oom_msg, max(8, Wr - 3)):
                        if yy >= Hr - 1: break
                        wput(wr, yy, 1, chunk.ljust(Wr - 3), curses.A_BOLD | curses.color_pair(3)); yy += 1
                est = estimate_launch(params, g, sy)
                title = "MEMORY ESTIMATE" + ("" if est["parsed"] else " (approx)")
                wput(wr, yy, 1, title.ljust(Wr - 3), curses.A_BOLD | curses.color_pair(5)); yy += 1
                if yy < Hr - 1 and Hr >= 28:
                    wput(wr, yy, 1, est["note"][:Wr - 3].ljust(Wr - 3), curses.A_DIM); yy += 1
                by_name = {r[0]: r for r in est["rows"]}
                summary_names = ["VRAM estimate", "est vs live", "calib delta", "other GPU apps", "GPU usable", "VRAM headroom",
                                 "GPU capacity", "GPU used now", "llama VRAM now", "RAM mapped", "RAM weights",
                                 "RAM available", "RAM headroom", "RAM note"]
                if Hr < 30:
                    summary_names = ["VRAM estimate", "est vs live", "other GPU apps", "GPU usable", "VRAM headroom"]
                    if not est["over"]:
                        summary_names += ["RAM mapped", "RAM weights", "RAM available", "RAM headroom"]
                summary = [by_name[n] for n in summary_names if n in by_name]
                detail = [r for r in est["rows"] if r[0] not in summary_names and r[0] not in ("GPU capacity", "GPU used now", "llama VRAM now", "raw estimate")]
                def put_row(name, val, bad):
                    nonlocal yy
                    if yy >= Hr - 1: return
                    attr = curses.A_NORMAL
                    if bad and est["over"]: attr = curses.color_pair(3) | curses.A_BOLD
                    elif bad: attr = curses.color_pair(2) | curses.A_BOLD
                    num = str(val) if isinstance(val, str) else f"{val:>8}"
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
                for name, mem in (g.get("others") or [])[:3]:
                    if yy >= Hr - 1: break
                    wput(wr, yy, 1, f"other {name[:18]} {mem} MiB".ljust(Wr - 3), curses.A_DIM); yy += 1
                bn = llm.get("bottleneck_detail") or llm.get("bottleneck", "-")
                advice = bottleneck_advice(llm.get("bottleneck") or bn, params, g, sy)
                adv = f"   B: {advice['text']}" if advice else ""
                if yy < Hr - 1:
                    wput(wr, yy, 1, f"decode tg {live.get('tg','-')} t/s   {bn}{adv}".ljust(Wr - 3), curses.A_BOLD | curses.color_pair(1)); yy += 1
                chart_h = 3
                if yy + chart_h < Hr - 4:
                    wbars(wr, yy, 1, chart_h, Wr - 2, hist.get("tg", []), 1)
                    yy += chart_h
                if yy < Hr - 1:
                    wput(wr, yy, 1, f"IN {fmt(llm.get('in',0))}  OUT {fmt(llm.get('gen',0))}  ctx {llm.get('fill','-')}%  SSD r {pr.get('ssd_r','-')}  PCIe tx {bus.get('tx','-')}".ljust(Wr - 3), curses.color_pair(4)); yy += 1
                if yy < Hr - 1:
                    wput(wr, yy, 1, f"CPU {pr.get('cpu','-')}%  RAM avail {sy.get('avail','-')}MiB  PSI io {sy.get('psi_io','-')}".ljust(Wr - 3), curses.color_pair(6)); yy += 1
                yy += 1
                for l in [f"L {'restart' if pid else 'launch'}   S stop   F fit   A last good   C pull   E export",
                          "W save preset   O next preset   Enter on model opens picker"]:
                    if yy < Hr - 1: wput(wr, yy, 1, l.ljust(Wr - 3), curses.color_pair(6)); yy += 1
                while yy < Hr - 1:
                    wput(wr, yy, 1, " " * (Wr - 3)); yy += 1
                wl.refresh(); wr.refresh()
        if tick or overlay_dirty:
            dur = time.time() - t0
            alert_txt = ', '.join(st.get('alerts', [])) or 'none'
            up = pr.get("uptime")
            up_s = f"{int(up)//3600}:{int(up)%3600//60:02d}:{int(up)%60:02d}" if isinstance(up, (int, float)) else "-"
            sess = f"server up {up_s}   tui {int(dur//60)}:{int(dur%60):02d}   IN {fmt(stats.get('in_tokens',0))}  OUT {fmt(stats.get('gen_tokens',0))}   cold={stats.get('cold_n',0)} warm={stats.get('warm_n',0)}   decode {fstats(stats.get('decode',{}))}   alerts: {alert_txt}"
            if oom_msg:
                sess = f"{oom_msg}   {sess}"
                alert_txt = oom_msg
            wbox(ws, 0, 0, 3, w, "session", 6)
            alerts = st.get("alerts", [])
            red = oom_msg or [a for a in alerts if a != "cache_reuse_disabled"]
            yellow = (not red) and ("cache_reuse_disabled" in alerts)
            wput(ws, 1, 2, sess.ljust(max(0, w - 4)),
                 curses.color_pair(3) if red else (curses.color_pair(2) if yellow else curses.A_DIM))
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
            if FIELDS[sel][2] == "sep": sel = next_field(sel, 1)
            key, label, kind = FIELDS[sel][0], FIELDS[sel][1], FIELDS[sel][2]
            if ch in (curses.KEY_UP, ord("k")): sel = next_field(sel, -1)
            elif ch in (curses.KEY_DOWN, ord("j")): sel = next_field(sel, 1)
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
                live_pid = server_pid()
                est_now = estimate_launch(params, g, sy)
                ask = None
                if live_pid: ask = f"restart pid {live_pid}?"
                elif est_now.get("over"): ask = "VRAM overflow, launch anyway?"
                if live_pid and est_now.get("over"): ask = f"restart pid {live_pid} with VRAM overflow?"
                if ask and not confirm(stdscr, ask):
                    status = "launch cancelled"; invalidate(); continue
                try:
                    newpid, argv = launch_server(params); launch_watch = newpid
                    estp = estimate_launch(params, g, sy)
                    launch_pending = {"id": newpid, "params": dict(params), "estimate": estp.get("vram_mib"),
                                      "usable": estp.get("usable")}
                    log_launch({"ts": time.time(), "id": newpid, "event": "planned", "params": dict(params),
                                "estimate": estp.get("vram_mib"), "usable": estp.get("usable"),
                                "other_mib": g.get("other_mib")})
                    status = f"launched pid={newpid}"
                except Exception as e: status = f"launch failed: {e}"
                invalidate()
            elif ch == ord("S"):
                live_pid = server_pid()
                if live_pid and not confirm(stdscr, f"stop pid {live_pid}?"):
                    status = "stop cancelled"; invalidate(); continue
                stop_server(); status = "stopped"; invalidate()
            elif ch == ord("R"): params = default_params(fingerprint(server_pid())); status = "reset to defaults"
            elif ch == ord("C"):
                fp = fingerprint(server_pid())
                if fp:
                    params = params_from_fp(fp); status = "pulled running cmdline"
                else:
                    status = "no running server to pull"
            elif ch == ord("F"):
                fit = fit_params(params, g, sy)
                if fit.get("already"):
                    status = "already fits"
                else:
                    lines = list(fit.get("changes") or ["no lighter set found"])
                    est = fit.get("est") or {}
                    lines.append(f"est {fit['est0'].get('vram_mib')} -> {est.get('vram_mib')}   usable {est.get('usable')}")
                    if not fit.get("ok"): lines.append("still overflow after fit")
                    if choose_lines(stdscr, "fit VRAM", lines) and fit.get("ok"):
                        params = dict(fit["params"]); status = "applied fit"
                    else:
                        status = "fit cancelled"
                invalidate()
            elif ch == ord("V"):
                cmd_expanded = not cmd_expanded; status = "argv expanded" if cmd_expanded else "argv short"
            elif ch == ord("B"):
                advice = bottleneck_advice(llm.get("bottleneck") or "", params, g, sy)
                if advice and advice.get("params"):
                    params = dict(advice["params"]); status = f"applied advice: {advice['text']}"
                elif advice:
                    status = advice["text"]
                else:
                    status = "no advice for this bottleneck"
            elif ch == ord("A"):
                lg = load_last_good()
                if lg:
                    params = dict(lg["params"]); status = last_good_label(params)
                else:
                    fit = fit_params(params, g, sy)
                    if fit.get("ok") and not fit.get("already"):
                        params = dict(fit["params"]); status = "applied fit, no last good"
                    elif fit.get("already"):
                        status = "already fits"
                    else:
                        status = "no last good"
                invalidate()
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
