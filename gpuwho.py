#!/usr/bin/env python3
"""gpuwho - who is using which GPU on this shared machine, and for how long.

    gpuwho                  status board, one tile per GPU (default)
    gpuwho -t               compact table instead of tiles
    gpuwho -w [SECS]        refresh continuously
    gpuwho -v               also list every process
    gpuwho -u USER | --me   only show GPUs used by USER / by you
    gpuwho --json           machine-readable output
    gpuwho free [-n N]      print free GPU ids, e.g. CUDA_VISIBLE_DEVICES=$(gpuwho free -n 2)
    gpuwho record           sampling loop that keeps usage history (run as a service)

Durations of running jobs come from the processes themselves. Idle times and
"no compute for X" need history, which is kept by `gpuwho record`
(installed as the systemd unit gpuwho-recorder.service).

Environment:
    GPUWHO_STATE        state file (default /var/lib/gpuwho/state.json)
    GPUWHO_TIERS        minutes for the yellow,light-red,red tiers (default 20,45,90)
    GPUWHO_NVIDIA_SMI   nvidia-smi binary to call (default nvidia-smi)
    NO_COLOR            disable colors
"""

import argparse
import json
import os
import pwd
import re
import shutil
import subprocess
import sys
import tempfile
import time

VERSION = "1.0"
STATE_PATH = os.environ.get("GPUWHO_STATE", "/var/lib/gpuwho/state.json")
NVIDIA_SMI = os.environ.get("GPUWHO_NVIDIA_SMI", "nvidia-smi")

UTIL_ACTIVE = 5          # % utilization that counts as "doing work"
FREE_MEM_MIB = 1024      # a GPU with less memory used than this (and no processes) is free
HELD_IDLE_MIN = 10       # processes present but no compute for this long -> flagged
RECENT_MIN = 15          # a GPU freed less than this ago is yellow: its user may be coming back
SESSION_GAP_S = 300      # a user's restarts within this gap count as one continuous session
RECORD_INTERVAL_S = 30
STALE_AFTER_S = 120      # recorder state older than this (or 3 intervals) is ignored
SPARK_MINUTES = 30


def parse_tiers():
    try:
        tiers = [float(x) * 60 for x in os.environ.get("GPUWHO_TIERS", "20,45,90").split(",")]
        if len(tiers) == 3 and tiers == sorted(tiers):
            return tiers
    except ValueError:
        pass
    return [20 * 60, 45 * 60, 90 * 60]


TIERS = parse_tiers()

# ---------------------------------------------------------------- data collection


def _smi(args):
    out = subprocess.run([NVIDIA_SMI] + args, capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or out.stdout.strip() or "nvidia-smi failed")
    return [[c.strip() for c in line.split(",")] for line in out.stdout.splitlines() if line.strip()]


def _num(s):
    try:
        return float(s)
    except ValueError:
        return None


def _boot_time():
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("btime"):
                return int(line.split()[1])
    return 0


BOOT_TIME = _boot_time()
CLK_TCK = os.sysconf("SC_CLK_TCK")
_user_cache = {}


def user_info(uid):
    if uid not in _user_cache:
        try:
            pw = pwd.getpwuid(uid)
            _user_cache[uid] = (pw.pw_name, pw.pw_gecos.split(",")[0].strip())
        except KeyError:
            _user_cache[uid] = (str(uid), "")
    return _user_cache[uid]


def proc_info(pid, fallback_name):
    """Owner, start time and command of a process; None fields if it is not visible."""
    info = {"pid": pid, "user": "?", "fullname": "", "start": None, "cmd": fallback_name}
    try:
        info["user"], info["fullname"] = user_info(os.stat(f"/proc/{pid}").st_uid)
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        info["start"] = BOOT_TIME + int(fields[19]) / CLK_TCK
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        if argv:
            prog = os.path.basename(argv[0])
            # show the script for interpreters: "python train.py" is more useful than "python"
            if prog.startswith(("python", "torchrun", "bash", "sh")) and len(argv) > 1:
                rest = [a for a in argv[1:] if not a.startswith("-")][:1]
                prog = " ".join([prog] + [os.path.basename(a) for a in rest])
            info["cmd"] = prog
            info["cmdline"] = " ".join(argv)
    except (OSError, IndexError, ValueError):
        pass
    return info


def snapshot():
    gpus = []
    for row in _smi(["--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,"
                     "temperature.gpu,power.draw", "--format=csv,noheader,nounits"]):
        idx, uuid, name, util, mused, mtot, temp, power = (row + [""] * 8)[:8]
        gpus.append({"index": int(idx), "uuid": uuid, "name": name,
                     "util": _num(util) or 0.0, "mem_used": _num(mused) or 0.0,
                     "mem_total": _num(mtot) or 0.0, "temp": _num(temp),
                     "power": _num(power), "procs": []})
    by_uuid = {g["uuid"]: g for g in gpus}
    for row in _smi(["--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
                     "--format=csv,noheader,nounits"]):
        uuid, pid, mem, pname = (row + [""] * 4)[:4]
        if uuid not in by_uuid or not pid.isdigit():
            continue
        p = proc_info(int(pid), os.path.basename(pname))
        p["mem"] = _num(mem) or 0.0
        by_uuid[uuid]["procs"].append(p)
    for g in gpus:
        # The driver keeps reporting ~100% on a GPU after some jobs exit, with no process and
        # no memory left. Nothing can run without a CUDA context, so treat that as idle.
        g["util_raw"] = g["util"]
        if not g["procs"] and g["mem_used"] < FREE_MEM_MIB:
            g["util"] = 0.0
    return gpus


# ---------------------------------------------------------------- history (recorder)


def load_state(path=STATE_PATH):
    try:
        with open(path) as f:
            state = json.load(f)
        return state if isinstance(state, dict) and "gpus" in state else None
    except (OSError, ValueError):
        return None


def update_state(state, gpus, now, interval=RECORD_INTERVAL_S):
    if not state:
        state = {"version": 1, "started": now, "gpus": {}}
    state["updated"] = now
    state["interval"] = interval
    for g in gpus:
        s = state["gpus"].setdefault(g["uuid"], {"sessions": {}, "spark": []})
        s["index"] = g["index"]
        if g["util"] >= UTIL_ACTIVE:
            s["last_active"] = now
        # utilization alone does not count: the driver can report 100% on a GPU with no
        # context at all (seen here after jobs exit), so "used" means processes or memory
        if g["procs"] or g["mem_used"] >= FREE_MEM_MIB:
            s["last_used"] = now
        if g["procs"]:
            s["last_users"] = sorted({p["user"] for p in g["procs"]})
        for user in {p["user"] for p in g["procs"]}:
            sess = s["sessions"].get(user)
            if sess and now - sess["last"] <= SESSION_GAP_S:
                sess["last"] = now
            else:
                s["sessions"][user] = {"start": now, "last": now}
        for user in list(s["sessions"]):
            if now - s["sessions"][user]["last"] > 86400:
                del s["sessions"][user]
        # per-minute utilization: [minute, sum, count]
        minute = int(now // 60)
        spark = s["spark"]
        if spark and spark[-1][0] == minute:
            spark[-1][1] += g["util"]
            spark[-1][2] += 1
        else:
            spark.append([minute, g["util"], 1])
        s["spark"] = [b for b in spark if b[0] > minute - SPARK_MINUTES]
    return state


def write_state(state, path):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".state.")
    with os.fdopen(fd, "w") as f:
        json.dump(state, f)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def record(path, interval):
    state = load_state(path)
    while True:
        t0 = time.time()
        try:
            state = update_state(state, snapshot(), t0, interval)
            write_state(state, path)
        except Exception as e:  # keep sampling through transient nvidia-smi errors
            print(f"gpuwho record: {e}", file=sys.stderr, flush=True)
        time.sleep(max(0.5, interval - (time.time() - t0)))


# ---------------------------------------------------------------- analysis


def analyze(gpus, state, now):
    """Classify each GPU and build one row per (GPU, user)."""
    fresh = bool(state) and now - state.get("updated", 0) <= max(STALE_AFTER_S, 3 * state.get("interval", 0))
    hist_all = state["gpus"] if fresh else {}
    rows = []
    for g in gpus:
        hist = hist_all.get(g["uuid"], {})
        g["history"] = bool(hist)
        last_active = hist.get("last_active")
        g["no_compute_s"] = (now - last_active) if last_active else (
            now - state["started"] if hist else None)
        spark = hist.get("spark", [])
        g["spark"] = {b[0]: b[1] / b[2] for b in spark}
        if not g["procs"] and g["mem_used"] < FREE_MEM_MIB:
            # minutes after the GPU was last used had no context, so any utilization then was bogus
            lu = hist.get("last_used")
            g["spark"] = {m: (0.0 if lu is None or m > lu // 60 else u) for m, u in g["spark"].items()}
        if g["procs"]:
            held_idle = (g["util"] < UTIL_ACTIVE and g["no_compute_s"] is not None
                         and g["no_compute_s"] >= HELD_IDLE_MIN * 60)
            g["state"] = "held" if held_idle else "busy"
        elif g["mem_used"] >= FREE_MEM_MIB:
            g["state"] = "hidden"   # memory in use, but no process visible from here
        else:
            g["state"] = "free"     # no process and no memory means no CUDA context
        last_used = hist.get("last_used")
        if g["state"] == "free" and hist:
            g["idle_s"] = now - (last_used or state["started"])
            g["idle_lower_bound"] = last_used is None
        else:
            g["idle_s"] = None
            g["idle_lower_bound"] = False
        # freed only a few minutes ago: the user is probably iterating and will be back
        g["last_users"] = hist.get("last_users", [])
        if g["state"] == "free" and last_used and g["idle_s"] < RECENT_MIN * 60:
            g["state"] = "recent"
            g["free_in_s"] = RECENT_MIN * 60 - g["idle_s"]

        users = {}
        for p in g["procs"]:
            users.setdefault(p["user"], []).append(p)
        if not users:
            rows.append({"gpu": g, "user": None})
        for user, procs in sorted(users.items()):
            starts = [p["start"] for p in procs if p["start"]]
            proc_age = now - min(starts) if starts else None
            sess = hist.get("sessions", {}).get(user)
            sess_age = now - sess["start"] if sess else None
            ages = [a for a in (proc_age, sess_age) if a is not None]
            runtime = max(ages) if ages else None
            tier = sum(runtime >= t for t in TIERS) if runtime is not None else 0
            cmds = sorted({p["cmd"] for p in procs})
            rows.append({"gpu": g, "user": user, "fullname": procs[0]["fullname"],
                         "procs": procs, "runtime": runtime, "tier": tier,
                         "cmd": ", ".join(cmds), "mem": sum(p["mem"] for p in procs)})
    return rows, fresh


# ---------------------------------------------------------------- rendering


class Style:
    def __init__(self, enabled):
        self.on = enabled

    def __call__(self, text, code):
        return f"\033[{code}m{text}\033[0m" if self.on and code else text


GREEN, BLUE, YELLOW, LRED, RED = "38;5;114", "38;5;75", "38;5;220", "38;5;210", "1;38;5;196"
ORANGE, GREY, SPARK = "38;5;208", "38;5;245", "38;5;110"
TIER_COLOR = [BLUE, YELLOW, LRED, RED]   # running <20m, ≥20m, ≥45m, ≥1h30m
TIER_MARK = ["", "!", "!!", "!!!"]
DIM, BOLD = "2", "1"
ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def fmt_dur(s):
    if s is None:
        return "?"
    s = int(s)
    if s < 60:
        return f"{s}s"
    m = s // 60
    if m < 60:
        return f"{m}m"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}h{m:02d}m"
    d, h = divmod(h, 24)
    return f"{d}d{h:02d}h"


def bar(frac, width, full="█", empty="░"):
    n = max(0, min(width, int(round(frac * width))))
    return full * n + empty * (width - n)


SPARK_CHARS = "▁▂▃▄▅▆▇█"


def sparkline(spark, now, minutes=SPARK_MINUTES):
    minute = int(now // 60)
    if minute not in spark:     # current minute not sampled yet: end the graph at the last one
        minute -= 1
    out = []
    for m in range(minute - minutes + 1, minute + 1):
        v = spark.get(m)
        if v is None:
            out.append("·")
        else:   # lowest bar only for "no real work", so light use stays visible
            out.append(SPARK_CHARS[0 if v < UTIL_ACTIVE else min(7, 1 + int(v / 100 * 7))])
    return "".join(out)


def visible_len(s):
    return len(ANSI_RE.sub("", s))


def pad(s, width, right=False):
    gap = " " * max(0, width - visible_len(s))
    return gap + s if right else s + gap


def clip(s, width):
    return s if len(s) <= width else s[:max(0, width - 1)] + "…"


def spread(left, right, width):
    """left and right on one line of the given visible width"""
    return left + " " * max(1, width - visible_len(left) - visible_len(right)) + right


class View:
    """Everything the renderers share: styling, per-GPU grouping, header and footer."""

    def __init__(self, rows, gpus, fresh, state, now, args, color):
        self.rows, self.gpus, self.fresh, self.state, self.now = rows, gpus, fresh, state, now
        self.args, self.color = args, color
        self.st = Style(color)
        self.me = pwd.getpwuid(os.getuid()).pw_name
        self.cols = shutil.get_terminal_size((120, 40)).columns
        self.users_of = {g["index"]: [r for r in rows if r["gpu"] is g and r["user"] is not None]
                         for g in gpus}
        self.shown = [g for g in gpus
                      if not args.user or any(r["user"] == args.user for r in self.users_of[g["index"]])]

    def last_user_text(self, g):
        users = [u for u in g["last_users"] if u != "?"]
        return (", ".join(users) + " · ") if users else ""

    def runtime(self, r):
        mark = "" if self.color else TIER_MARK[r["tier"]]
        return fmt_dur(r["runtime"]) + (f" {mark}" if mark else "")

    def gpu_color(self, g):
        users = self.users_of[g["index"]]
        tier = max((r["tier"] for r in users), default=0)
        if g["state"] == "free":
            return GREEN
        if g["state"] in ("recent", "hidden"):
            return YELLOW
        if tier == 0 and g["state"] == "held":
            return ORANGE
        return TIER_COLOR[tier]

    def header(self, width):
        st, now = self.st, self.now
        names = " / ".join(sorted({g["name"].replace("NVIDIA ", "") for g in self.gpus}))
        line1 = spread(st(os.uname().nodename, BOLD) + st(f" · {len(self.gpus)}× {names}", GREY),
                       st(time.strftime("%a %H:%M:%S", time.localtime(now)), GREY), width)
        count = {s: sum(g["state"] == s for g in self.gpus) for s in ("free", "recent", "busy", "held", "hidden")}
        chips = [st(f"● {count['free']} free", BOLD + ";" + GREEN)]
        if count["recent"]:
            chips.append(st(f"● {count['recent']} just freed", YELLOW))
        chips.append(st(f"● {count['busy']} busy", BLUE))
        if count["held"]:
            chips.append(st(f"● {count['held']} held idle", ORANGE))
        if count["hidden"]:
            chips.append(st(f"● {count['hidden']} unknown", YELLOW))
        if self.fresh:
            hist = st(f"history ✓ every {self.state.get('interval', 0):g}s", GREY)
        else:
            hist = st("history ✗ recorder " + ("stale" if self.state else "not running"), ORANGE)
        return [line1, spread("   ".join(chips), hist, width)]

    def footer(self):
        st, out = self.st, []
        free = [g["index"] for g in self.gpus if g["state"] == "free"]
        if free:
            ids = ",".join(map(str, free))
            out.append(st(f"✔ Free: {ids}", BOLD + ";" + GREEN) + st(f"   →  export CUDA_VISIBLE_DEVICES={ids}", GREY))
        else:
            out.append(st("✖ No free GPU right now", BOLD + ";" + LRED))
        recent = [g for g in self.gpus if g["state"] == "recent"]
        if recent:
            where = ", ".join(f"{g['index']} ({self.last_user_text(g)}{fmt_dur(g['idle_s'])} ago)" for g in recent)
            out.append(st(f"◔ Just freed, owner may come back: GPU {where}. "
                          f"Check with them before using; green after {RECENT_MIN}m idle.", YELLOW))

        red = {}
        for r in self.rows:
            if r["user"] is not None and r["tier"] == 3:
                red.setdefault((r["user"], r["fullname"]), []).append(r)
        for (u, full), rs in sorted(red.items()):
            who = f"{u} ({full})" if full and full != u else u
            where = ", ".join(f"{r['gpu']['index']} ({fmt_dur(r['runtime'])})" for r in rs)
            out.append(st(f"▲ {who} on GPU {where}, running ≥ {fmt_dur(TIERS[2])}: ok to ask them to preempt", RED))
        for g in self.gpus:
            if g["state"] == "held":
                who = ", ".join(r["user"] for r in self.users_of[g["index"]])
                out.append(st(f"◌ GPU {g['index']}: {who} holds {g['mem_used']/1024:.0f}G "
                              f"without computing for {fmt_dur(g['no_compute_s'])}", ORANGE))
            if g["state"] == "hidden":
                out.append(st(f"? GPU {g['index']}: {g['mem_used']/1024:.0f}G in use but no process visible "
                              f"(container / other namespace?)", YELLOW))

        per_user = {}
        for r in self.rows:
            if r["user"] not in (None, "?"):
                per_user.setdefault(r["user"], set()).add(r["gpu"]["index"])
        if per_user:
            parts = [f"{u} {len(ix)}" for u, ix in sorted(per_user.items(), key=lambda kv: (-len(kv[1]), kv[0]))]
            out.append(st("GPUs per user: " + " · ".join(parts), GREY))

        t = [fmt_dur(x) for x in TIERS]
        m = (lambda i: "") if self.color else (lambda i: " " + TIER_MARK[i])
        out.append(st("idle ", GREY) + "  ".join([
            st("● free", GREEN), st(f"● just freed <{RECENT_MIN}m", YELLOW), st("● held, 0% util", ORANGE)])
            + st("    running ", GREY) + "  ".join([
            st(f"● <{t[0]}", BLUE), st(f"● ≥{t[0]}{m(1)}", YELLOW), st(f"● ≥{t[1]}{m(2)}", LRED),
            st(f"● ≥{t[2]}{m(3)} preempt", RED)]) + st("    ★ you", GREY))
        return out

    def processes(self):
        st, out = self.st, [self.st("processes", BOLD)]
        for g in self.shown:
            for r in self.users_of[g["index"]]:
                for p in sorted(r["procs"], key=lambda p: p["pid"]):
                    age = fmt_dur(self.now - p["start"]) if p["start"] else "?"
                    line = (f"  GPU {g['index']:<2} {r['user']:<10} pid {p['pid']:<8} {p['mem']/1024:5.1f}G  "
                            f"up {age:<6} {p.get('cmdline', p['cmd'])}")
                    out.append(st(clip(line, self.cols), GREY))
        return out


def render_tiles(v):
    st, now = v.st, v.now
    n = max(1, len(v.shown))
    per_row = max(1, min(n, (v.cols + 1) // 25))
    per_row = -(-n // -(-n // per_row))       # balance rows: 10 GPUs -> 5+5, not 6+4
    tile_w = max(24, min(34, (v.cols + 1) // per_row - 1))
    inner = tile_w - 2          # between the borders
    c = inner - 2               # text width inside the padding
    grid_w = per_row * (tile_w + 1) - 1

    def tile(g):
        col = v.gpu_color(g)
        body = []
        users = v.users_of[g["index"]]
        if g["state"] == "free":
            body.append(st("● FREE", BOLD + ";" + GREEN))
            if g["idle_s"] is not None:
                body.append(st(f"idle {'≥' if g['idle_lower_bound'] else ''}{fmt_dur(g['idle_s'])}", GREEN))
            else:
                body.append(st("idle time unknown", GREY))
        elif g["state"] == "recent":
            body.append(st("● JUST FREED", BOLD + ";" + YELLOW))
            last = [u for u in g["last_users"] if u != "?"]
            who = ", ".join(u + (" ★" if u == v.me else "") for u in last) or "used"
            body.append(st(clip(f"{who} · {fmt_dur(g['idle_s'])} ago", c), YELLOW))
            body.append(st(clip(f"green in {fmt_dur(g['free_in_s'])}", c), GREY))
        elif g["state"] == "hidden":
            body.append(st("● IN USE", BOLD + ";" + YELLOW))
            body.append(st(clip("no visible process", c), GREY))
        for r in users:
            tc = TIER_COLOR[r["tier"]]
            name = ("unknown" if r["user"] == "?" else r["user"]) + (" ★" if r["user"] == v.me else "")
            run = v.runtime(r)
            body.append(spread(st("● " + clip(name, c - len(run) - 3), BOLD + ";" + tc), st(run, tc), c))
            body.append(st("  " + clip(r["cmd"], c - 2), GREY))
            if r["tier"] == 3:
                body.append(st(clip("▲ ask to preempt", c), RED))
        if g["state"] == "held":
            body.append(st(clip(f"◌ 0% for {fmt_dur(g['no_compute_s'])}", c), ORANGE))
        mem = f"{g['mem_used']/1024:.0f}/{g['mem_total']/1024:.0f}G"
        frac = g["mem_used"] / g["mem_total"] if g["mem_total"] else 0
        bottom = [st("mem  ", GREY) + st(bar(frac, c - 5 - len(mem) - 1), col) + " " + mem]
        util = f"{g['util']:3.0f}%"
        w = c - 5 - len(util) - 1
        graph = sparkline(g["spark"], now, w) if v.fresh else bar(g["util"] / 100, w)
        bottom.append(st("util ", GREY) + st(graph, SPARK) + " " + util)
        return col, body, bottom

    title_of = lambda g: f" GPU {g['index']} "
    out = v.header(grid_w) + [""]
    if not v.shown:
        out.append(st(f"(no GPUs in use by {v.args.user})", GREY))
    for i in range(0, len(v.shown), per_row):
        row = v.shown[i:i + per_row]
        tiles = [tile(g) for g in row]
        height = max(len(b) for _, b, _ in tiles)
        lines = [[] for _ in range(height + 4)]
        for g, (col, body, bottom) in zip(row, tiles):
            t = title_of(g)
            lines[0].append(st("╭─", col) + st(t, BOLD + ";" + col) + st("─" * (inner - 1 - len(t)) + "╮", col))
            content = body + [""] * (height - len(body)) + bottom
            for j, text in enumerate(content):
                lines[1 + j].append(st("│", col) + " " + pad(text, c) + " " + st("│", col))
            lines[-1].append(st("╰" + "─" * inner + "╯", col))
        out += [" ".join(l) for l in lines]
    out.append("")
    out += v.footer()
    if v.args.verbose:
        out += [""] + v.processes()
    return "\n".join(out)


def render_table(v):
    st, now = v.st, v.now
    show_spark = v.fresh and v.cols >= 120
    hdr = ["GPU", "STATE", "UTIL", "MEMORY", "", "USER", "RUNNING", "JOB"]
    widths = [3, 7, 5, 8, 11, 12, 9]
    if show_spark:
        hdr.insert(5, f"UTIL, LAST {SPARK_MINUTES} MIN")
        widths.insert(5, SPARK_MINUTES)
    ngpu = len(widths) - 2   # columns that describe the GPU rather than the user
    out = v.header(min(v.cols, sum(widths) + 2 * len(widths) + 20)) + [""]
    out.append(st("  ".join(pad(h, w, right=(h == "UTIL")) for h, w in zip(hdr, widths + [0])).rstrip(), BOLD))
    for g in v.shown:
        col = v.gpu_color(g)
        cells = [pad(str(g["index"]), 3, True), pad(st(g["state"], col), 7),
                 pad(f"{g['util']:.0f}%", 5, True), st(bar(g["mem_used"] / (g["mem_total"] or 1), 8), col),
                 pad(f"{g['mem_used']/1024:.1f}/{g['mem_total']/1024:.0f}G", 11, True)]
        if show_spark:
            cells.append(st(sparkline(g["spark"], now), SPARK))
        users = v.users_of[g["index"]]
        if not users:
            if g["state"] == "free":
                note = (st(f"idle {'≥' if g['idle_lower_bound'] else ''}{fmt_dur(g['idle_s'])}", GREEN)
                        if g["idle_s"] is not None else st("idle time unknown", GREY))
            elif g["state"] == "recent":
                note = st(f"just freed · {v.last_user_text(g)}{fmt_dur(g['idle_s'])} ago "
                          f"(green in {fmt_dur(g['free_in_s'])})", YELLOW)
            else:
                note = st("no visible process", YELLOW)
            out.append("  ".join(cells + [pad(st("—", GREY), 12), pad("", 9), note]))
        for k, r in enumerate(users):
            tc = TIER_COLOR[r["tier"]]
            note = r["cmd"]
            if g["state"] == "held":
                note += st(f"  · 0% for {fmt_dur(g['no_compute_s'])}", ORANGE)
            if r["tier"] == 3:
                note += st("  · ▲ ok to ask to preempt", RED)
            name = r["user"] + (" ★" if r["user"] == v.me else "")
            lead = cells if k == 0 else [" " * w for w in widths[:ngpu]]
            out.append("  ".join(lead + [pad(st(name, tc), 12), pad(st(v.runtime(r), tc), 9), note]))
    out.append("")
    out += v.footer()
    if v.args.verbose:
        out += [""] + v.processes()
    return "\n".join(out)


def to_json(rows, gpus, fresh, now):
    res = {"time": now, "host": os.uname().nodename, "history": fresh, "gpus": []}
    for g in gpus:
        users = [{"user": r["user"], "fullname": r["fullname"], "running_s": r["runtime"],
                  "tier": ["ok", "long", "longer", "preempt"][r["tier"]], "job": r["cmd"],
                  "mem_mib": r["mem"],
                  "pids": [p["pid"] for p in r["procs"]]} for r in rows
                 if r["gpu"] is g and r["user"] is not None]
        res["gpus"].append({k: g[k] for k in ("index", "uuid", "name", "state", "util", "mem_used",
                                              "mem_total", "temp", "power", "idle_s", "no_compute_s", "last_users", "util_raw")}
                           | {"users": users})
    return json.dumps(res, indent=2)


# ---------------------------------------------------------------- main


def main():
    argv = sys.argv[1:]
    cmd = argv.pop(0) if argv and argv[0] in ("free", "record", "status") else "status"

    if cmd == "record":
        ap = argparse.ArgumentParser(prog="gpuwho record", description="sample GPUs and keep history")
        ap.add_argument("--state", default=STATE_PATH, help=f"state file (default {STATE_PATH})")
        ap.add_argument("--interval", type=float, default=RECORD_INTERVAL_S)
        a = ap.parse_args(argv)
        record(a.state, a.interval)
        return 0

    if cmd == "free":
        ap = argparse.ArgumentParser(prog="gpuwho free",
                                     description="print comma-separated free GPU ids (exit 1 if fewer than N)")
        ap.add_argument("-n", type=int, default=None, help="number of GPUs wanted")
        a = ap.parse_args(argv)
        now = time.time()
        gpus = snapshot()
        analyze(gpus, load_state(), now)
        free = [g for g in gpus if g["state"] == "free"]
        # healthy GPUs first, then those idle longest
        free.sort(key=lambda g: (-(g["idle_s"] or 0), g["index"]))
        pick = free[:a.n] if a.n else free
        if a.n and len(pick) < a.n:
            # only then fall back to just-freed GPUs, whose owner may come back
            recent = sorted((g for g in gpus if g["state"] == "recent"), key=lambda g: -g["idle_s"])
            extra = recent[:a.n - len(pick)]
            for g in extra:
                print(f"gpuwho: warning: GPU {g['index']} was freed {fmt_dur(g['idle_s'])} ago"
                      + (f" by {', '.join(g['last_users'])}" if g["last_users"] else "")
                      + "; they may come back", file=sys.stderr)
            pick += extra
        print(",".join(str(g["index"]) for g in sorted(pick, key=lambda g: g["index"])))
        return 0 if (a.n is None or len(pick) >= a.n) and pick else 1

    ap = argparse.ArgumentParser(prog="gpuwho", description=__doc__.split("\n\n")[0],
                                 epilog="other commands: gpuwho free [-n N], gpuwho record",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-w", "--watch", nargs="?", type=float, const=5, metavar="SECS",
                    help="refresh every SECS seconds (default 5)")
    ap.add_argument("-v", "--verbose", action="store_true", help="list every process")
    ap.add_argument("-t", "--table", action="store_true", help="compact table instead of tiles")
    ap.add_argument("-u", "--user", help="only show this user's GPUs")
    ap.add_argument("--me", action="store_true", help="only show your own GPUs")
    ap.add_argument("--json", action="store_true", help="JSON output")
    ap.add_argument("--color", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("--version", action="version", version=f"gpuwho {VERSION}")
    args = ap.parse_args(argv)
    if args.me:
        args.user = pwd.getpwuid(os.getuid()).pw_name
    color = args.color == "always" or (args.color == "auto" and sys.stdout.isatty()
                                       and "NO_COLOR" not in os.environ)

    def once():
        now = time.time()
        gpus = snapshot()
        state = load_state()
        rows, fresh = analyze(gpus, state, now)
        if args.json:
            return to_json(rows, gpus, fresh, now)
        view = View(rows, gpus, fresh, state, now, args, color)
        return render_table(view) if args.table else render_tiles(view)

    if not args.watch:
        print(once())
        return 0
    # full-screen live view on the alternate screen; redraw in place to avoid flicker
    sys.stdout.write("\033[?1049h\033[?25l")
    try:
        while True:
            text = once().replace("\n", "\033[K\n")
            sys.stdout.write("\033[H" + text + "\033[K\n" + Style(color)(
                f"refreshing every {args.watch:g}s · Ctrl-C to quit", GREY) + "\033[K\033[J")
            sys.stdout.flush()
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0
    finally:
        sys.stdout.write("\033[?25h\033[?1049l")
        sys.stdout.flush()


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    try:
        sys.exit(main())
    except (RuntimeError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"gpuwho: {e}", file=sys.stderr)
        sys.exit(2)
    except BrokenPipeError:
        sys.exit(0)
