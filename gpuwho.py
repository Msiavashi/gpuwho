#!/usr/bin/env python3
"""gpuwho - who is using which GPU on this shared machine, and for how long.

    gpuwho                  status board, one tile per GPU (default)
    gpuwho -t               compact table instead of tiles
    gpuwho -w [SECS]        refresh continuously
    gpuwho -v               also list every process
    gpuwho -u USER | --me   only show GPUs used by USER / by you
    gpuwho --json           machine-readable output
    gpuwho free [-n N]      print free GPU ids, e.g. CUDA_VISIBLE_DEVICES=$(gpuwho free -n 2)
    gpuwho usage            GPU-hours per user from the permanent ledger (see gpuwho usage -h)
    gpuwho record           sampling loop that keeps usage history (run as a service)

Durations of running jobs come from the processes themselves. Idle times and
"no compute for X" need history, which is kept by `gpuwho record`
(installed as the systemd unit gpuwho-recorder.service).

The status board also lists, per user, the GPU memory, GPU compute and system RAM held
right now. Per-process compute comes from `nvidia-smi pmon`; where that gives no figure,
a GPU's utilization is split between its processes in proportion to the memory they hold.

The recorder also keeps a permanent ledger of GPU-hours per user and day (usage.json next
to the state file, never trimmed). 1 GPU-hour is one whole GPU for one hour. What a user
holds of a GPU is max(share of its memory, share of its compute). Every sample of dt seconds
charges, depending on GPUWHO_CHARGE:

    whole   every GPU with a process on it costs dt, split between its users by what they
            hold of it: 10 GPUs held for an hour are 10 GPU-hours, however full they are
    share   each user pays dt * what they hold of the GPU
    auto    (default) whole on machines with several GPUs, share on a machine with one

Memory, compute and "held idle" (time held while computing below 5%) are recorded
separately as well, together with system RAM.

Limits: a process is charged to the Unix user that owns it, so containers started as root
show up as root (use `docker run --user $(id -u):$(id -g)`). The ledger is a root-owned
file that anyone with sudo can edit. Time when the recorder was down is charged to nobody.

Environment:
    GPUWHO_STATE        state file (default /var/lib/gpuwho/state.json)
    GPUWHO_USAGE        usage ledger (default usage.json next to the state file)
    GPUWHO_CHARGE       how the ledger charges a GPU: auto, whole or share (default auto)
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

VERSION = "1.1"
STATE_PATH = os.environ.get("GPUWHO_STATE", "/var/lib/gpuwho/state.json")
USAGE_PATH = os.environ.get("GPUWHO_USAGE") or os.path.join(os.path.dirname(STATE_PATH), "usage.json")
CHARGE = os.environ.get("GPUWHO_CHARGE", "auto").strip().lower()
NVIDIA_SMI = os.environ.get("GPUWHO_NVIDIA_SMI", "nvidia-smi")

UTIL_ACTIVE = 5          # % utilization that counts as "doing work"
FREE_MEM_MIB = 1024      # a GPU with less memory used than this (and no processes) is free
HELD_IDLE_MIN = 10       # processes present but no compute for this long -> flagged
RECENT_MIN = 15          # a GPU freed less than this ago is yellow: its user may be coming back
SESSION_GAP_S = 300      # a user's restarts within this gap count as one continuous session
RECORD_INTERVAL_S = 30
STALE_AFTER_S = 120      # recorder state older than this (or 3 intervals) is ignored
SPARK_MINUTES = 30
PSS_MIN_MIB = 64         # exact RAM (Pss) is only worth reading for processes at least this big
PSS_REFRESH_S = 600      # the recorder measures a process's Pss this often and scales its RSS between
PSS_BUDGET_S = 5         # and never spends longer than this per sample on it (large jobs are slow to read)
RAM_CHARGE_MIB = 1024    # RAM of users without a GPU job enters the ledger from this much
RAM_SHOW_FRAC = 0.05     # users without a GPU job are listed when they hold this share of RAM
USAGE_DAYS = 30          # period of the LAST 30D column and default of `gpuwho usage`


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


def process_util():
    """Compute per process from `nvidia-smi pmon`: {(gpu index, pid): percent, None for "-"}.

    None if pmon is not available or prints something else than expected."""
    try:
        out = subprocess.run([NVIDIA_SMI, "pmon", "-c", "1", "-s", "um"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    cols, res = None, {}
    for line in out.stdout.splitlines():
        if line.startswith("#"):
            names = line.lstrip("#").split()
            if "pid" in names and "sm" in names:
                cols = (names.index("gpu") if "gpu" in names else 0, names.index("pid"), names.index("sm"))
            continue
        fields = line.split()
        if cols is None or len(fields) <= max(cols):
            continue
        gpu, pid, sm = (fields[i] for i in cols)
        if not gpu.isdigit() or not pid.isdigit():
            continue
        key, sm = (int(gpu), int(pid)), _num(sm)
        if res.get(key) is not None and sm is not None:
            sm += res[key]      # a process listed once per type (C and G)
        res[key] = sm if sm is not None else res.get(key)
    return res if cols else None


def _proc_kb(path, key):
    """Value in kB of a `Key:  123 kB` line in a /proc file, None if it has no such line."""
    with open(path) as f:
        for line in f:
            if line.startswith(key):
                return int(line.split()[1])
    return None


_pss_cache = {}


def host_memory(exact):
    """System RAM in MiB: total, available and the amount held per user.

    Per process this is the resident set (VmRSS), which counts pages shared between
    processes once for each of them. With `exact`, processes of PSS_MIN_MIB or more are
    measured by their proportional set size instead, so shared pages count once. That needs
    root for other users' processes; "exact" in the result says whether it worked.

    Reading Pss walks the whole page table of a process, which takes long for jobs of many
    GiB. So a process is measured every PSS_REFRESH_S and its RSS scaled by the Pss/RSS
    found then, and one call spends at most PSS_BUDGET_S measuring."""
    mem = {"total": 0.0, "available": 0.0, "exact": bool(exact), "users": {}}
    now, seen = time.monotonic(), set()
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                mem["total"] = int(line.split()[1]) / 1024
            elif line.startswith("MemAvailable:"):
                mem["available"] = int(line.split()[1]) / 1024
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            uid = os.stat(f"/proc/{pid}").st_uid
            kb = _proc_kb(f"/proc/{pid}/status", "VmRSS:")
        except (OSError, ValueError, IndexError):
            continue
        if kb is None:      # kernel thread or zombie
            continue
        if exact and kb >= PSS_MIN_MIB * 1024:
            seen.add(pid)
            known = _pss_cache.get(pid)     # (measured at, uid, Pss/RSS)
            if known and known[1] != uid:
                known = None                # the pid now belongs to another process
            if not (known and now - known[0] < PSS_REFRESH_S) and time.monotonic() - now < PSS_BUDGET_S:
                try:
                    pss = _proc_kb(f"/proc/{pid}/smaps_rollup", "Pss:")
                except (OSError, ValueError, IndexError):
                    pss = None
                known = _pss_cache[pid] = (now, uid, min(1.0, pss / kb)) if pss is not None else None
            if known:
                kb *= known[2]
            else:
                mem["exact"] = False
        user = user_info(uid)[0]
        mem["users"][user] = mem["users"].get(user, 0.0) + kb / 1024
    if exact:
        for pid in set(_pss_cache) - seen:
            del _pss_cache[pid]
    mem["users"] = {u: round(m, 1) for u, m in mem["users"].items()}
    return mem


def snapshot(per_process=True):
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
    if per_process and any(g["procs"] for g in gpus):
        pmon = process_util()
        for g in gpus:
            procs = g["procs"]
            if not procs:
                continue
            utils = [pmon.get((g["index"], p["pid"])) for p in procs] if pmon is not None else [None]
            g["util_by"] = "process"
            if any(u is None for u in utils):
                # no figure per process: split the GPU's utilization by memory held
                total = sum(p["mem"] for p in procs)
                utils = [g["util"] * (p["mem"] / total if total else 1 / len(procs)) for p in procs]
                g["util_by"] = "memory"
            for p, u in zip(procs, utils):
                p["util"] = u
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
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def record(path, interval, usage_path=None):
    usage_path = usage_path or os.environ.get("GPUWHO_USAGE") or os.path.join(
        os.path.dirname(os.path.abspath(path)), "usage.json")
    state = load_state(path)
    usage = None
    while True:
        t0 = time.time()
        try:
            gpus = snapshot()
            host = host_memory(exact=True)
            state = update_state(state, gpus, t0, interval)
            state["host"] = host
            write_state(state, path)
            if usage is None:
                usage = open_usage(usage_path)
            usage = update_usage(usage, gpus, host, t0, interval)
            write_state(usage, usage_path)
        except Exception as e:  # keep sampling through transient nvidia-smi errors
            print(f"gpuwho record: {e}", file=sys.stderr, flush=True)
        time.sleep(max(0.5, interval - (time.time() - t0)))


# ---------------------------------------------------------------- usage ledger


def load_usage(path=USAGE_PATH):
    """The ledger for reading, None if there is none (or none that can be read)."""
    try:
        with open(path) as f:
            usage = json.load(f)
        return usage if isinstance(usage, dict) and isinstance(usage.get("days"), dict) else None
    except (OSError, ValueError):
        return None


def open_usage(path):
    """The ledger for the recorder to continue; a new one if there is no file yet.

    A file that is there but cannot be parsed is set aside, never overwritten."""
    try:
        with open(path) as f:
            usage = json.load(f)
        if isinstance(usage, dict) and isinstance(usage.get("days"), dict):
            return usage
    except FileNotFoundError:
        return {"version": 1, "days": {}}
    except ValueError:
        pass
    aside = f"{path}.unreadable-{time.strftime('%Y%m%d-%H%M%S')}"
    while os.path.exists(aside):
        aside += "x"
    os.rename(path, aside)
    print(f"gpuwho record: usage ledger {path} cannot be parsed; kept as {aside}, starting a new one",
          file=sys.stderr, flush=True)
    return {"version": 1, "days": {}}


def charge_rule(n_gpus, setting=None):
    """"whole": every GPU with a process on it costs one GPU-hour per hour, split between its
    users when several share it. "share": a user pays only the part of a GPU held.
    GPUWHO_CHARGE=auto (default) is whole on machines with several GPUs, where a job takes
    whole GPUs, and share on a machine with one GPU, which people use at the same time."""
    setting = CHARGE if setting is None else setting
    if setting in ("whole", "share"):
        return setting
    return "whole" if n_gpus > 1 else "share"


def update_usage(usage, gpus, host, now, interval=RECORD_INTERVAL_S, rule=None):
    """Add one sample to the ledger. Each user on a GPU holds
    max(share of its memory held, share of its compute used) of it. With the "share" rule that
    is what they are charged; with "whole" the GPU is charged in full, split by those holdings."""
    rule = rule or charge_rule(len(gpus))
    if not usage:
        usage = {"version": 1, "days": {}}
    last = usage.get("updated")
    # at most two intervals per sample, so time when the recorder was down is charged to nobody
    dt = interval if last is None else min(max(0.0, now - last), 2 * interval)
    usage.setdefault("since", now)
    usage["updated"] = now
    usage["host"] = os.uname().nodename
    usage["charge"] = rule
    usage["gpus"] = {"count": len(gpus), "names": sorted({g["name"] for g in gpus}),
                     "mem_total": sum(g["mem_total"] for g in gpus)}
    day = usage["days"].setdefault(time.strftime("%Y-%m-%d", time.localtime(now)), {})

    def add(user, field, value):
        if value:
            rec = day.setdefault(user, {})
            rec[field] = round(rec.get(field, 0.0) + value, 3)

    on_gpu = set()
    for g in gpus:
        held = {}
        for p in g["procs"]:
            mem, util = held.get(p["user"], (0.0, 0.0))
            held[p["user"]] = (mem + p["mem"], util + p.get("util", 0.0))
        part = {}
        for user, (mem, util_pct) in held.items():
            mem = min(1.0, mem / g["mem_total"]) if g["mem_total"] else 0.0
            util = min(1.0, util_pct / 100)
            part[user] = (mem, util, util_pct)
        weight = sum(max(m, u) for m, u, _ in part.values())
        for user, (mem, util, util_pct) in part.items():
            if rule == "whole":     # the GPU in full, split by what each user holds of it
                charged = max(mem, util) / weight if weight else 1 / len(part)
            else:
                charged = max(mem, util)
            add(user, "gpu_s", dt * charged)
            add(user, "mem_s", dt * mem)
            add(user, "util_s", dt * util)
            if util_pct < UTIL_ACTIVE:
                add(user, "idle_s", dt * (charged if rule == "whole" else mem))
        on_gpu.update(held)
    for user in on_gpu:
        add(user, "wall_s", dt)
    for user, mib in (host or {}).get("users", {}).items():
        if user in on_gpu or (user != "root" and mib >= RAM_CHARGE_MIB):
            add(user, "ram_gib_s", dt * mib / 1024)
            add(user, "ram_s", dt)
    return usage


def since_day(text, now):
    """First day (YYYY-MM-DD, local time) of a period given as 30d, today, all or a date.

    None for all; ValueError if it is none of these. Nd is the last N days including today."""
    text = text.strip().lower()
    if text == "all":
        return None
    if text == "today":
        text = "1d"
    m = re.fullmatch(r"(\d{1,5})d", text)
    if m:
        return time.strftime("%Y-%m-%d", time.localtime(now - max(0, int(m.group(1)) - 1) * 86400))
    return time.strftime("%Y-%m-%d", time.strptime(text, "%Y-%m-%d"))


def usage_totals(usage, start=None):
    """{user: {field: seconds}} summed over the days from `start` on."""
    totals = {}
    for day, users in usage.get("days", {}).items():
        if start and day < start:
            continue
        for user, rec in users.items():
            t = totals.setdefault(user, {})
            for k, v in rec.items():
                t[k] = t.get(k, 0.0) + v
    return totals


def is_person(user):
    """root, unknown owners and UIDs without a name are not somebody to compare with."""
    return user not in ("root", "?") and not user.isdigit()


def usage_report(usage, start, now, extra=()):
    """GPU-hours per user from `start` on: people by charged hours, then root and unknown."""
    # listed: everybody who was ever on a GPU, also with nothing in this period, and those asked
    # for. Holding RAM alone does not make somebody (or some system account) a GPU user.
    known = {u for users in usage["days"].values() for u, rec in users.items() if rec.get("wall_s")}
    known.update(extra)
    totals = {u: t for u, t in usage_totals(usage, start).items() if u in known}
    for user in known:
        totals.setdefault(user, {})
    hours = lambda u, k: totals[u].get(k, 0.0) / 3600
    by_hours = lambda u: (-hours(u, "gpu_s"), u)
    people = sorted((u for u in totals if is_person(u)), key=by_hours)
    others = sorted((u for u in totals if not is_person(u)), key=by_hours)
    total = sum(hours(u, "gpu_s") for u in people)
    fair = 100 / len(people) if people else None
    users = []
    for u in people + others:
        share = 100 * hours(u, "gpu_s") / total if is_person(u) and total else None
        ram_s = totals[u].get("ram_s", 0.0)
        users.append({"user": u, "person": is_person(u), "gpu_hours": hours(u, "gpu_s"), "share": share,
                      "vs_fair": share - fair if share is not None else None,
                      "mem_hours": hours(u, "mem_s"), "util_hours": hours(u, "util_s"),
                      "idle_hours": hours(u, "idle_s"), "on_gpu_hours": hours(u, "wall_s"),
                      "avg_ram_gib": totals[u].get("ram_gib_s", 0.0) / ram_s if ram_s else None})
    day = lambda t: time.strftime("%Y-%m-%d", time.localtime(t))
    since = day(usage["since"]) if usage.get("since") else None
    days = {d: {u: rec.get("gpu_s", 0.0) / 3600 for u, rec in sorted(us.items()) if rec.get("gpu_s")}
            for d, us in sorted(usage["days"].items()) if not start or d >= start}
    return {"host": usage.get("host", os.uname().nodename), "from": start or since, "to": day(now),
            "ledger_since": since, "charge": usage.get("charge", "share"), "fair_share": fair,
            "priority": sorted(people, key=lambda u: (hours(u, "gpu_s"), u)), "users": users,
            "days": {d: us for d, us in days.items() if us}}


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
                         "cmd": ", ".join(cmds), "mem": sum(p["mem"] for p in procs),
                         "util": min(100.0, sum(p.get("util", 0.0) for p in procs))})
    return rows, fresh


def summarize_users(rows, gpus, host, usage, now):
    """One entry per user over all GPUs, most GPU memory first, then the users without a
    GPU job who hold a large part of the system RAM."""
    mem_total = sum(g["mem_total"] for g in gpus)
    ram = host.get("users", {})
    hours = None
    if usage:
        totals = usage_totals(usage, since_day(f"{USAGE_DAYS}d", now))
        hours = {u: t.get("gpu_s", 0.0) / 3600 for u, t in totals.items()}
    seen = {}
    for r in rows:
        if r["user"] is None:
            continue
        s = seen.setdefault(r["user"], {"user": r["user"], "fullname": r["fullname"], "gpu_job": True,
                                        "gpus": 0, "mem": 0.0, "util": 0.0, "runtime": None, "tier": 0})
        s["gpus"] += 1
        s["mem"] += r["mem"]
        s["util"] += r["util"]
        s["tier"] = max(s["tier"], r["tier"])
        if r["runtime"] is not None:
            s["runtime"] = max(s["runtime"] or 0, r["runtime"])
    users = sorted(seen.values(), key=lambda s: (-s["mem"], s["user"]))
    big = [(mib, u) for u, mib in ram.items()
           if u not in seen and u != "root" and mib >= RAM_SHOW_FRAC * host.get("total", 0) > 0]
    for mib, u in sorted(big, key=lambda x: (-x[0], x[1])):
        users.append({"user": u, "fullname": "", "gpu_job": False, "gpus": 0, "mem": 0.0, "util": 0.0,
                      "runtime": None, "tier": 0})
    for s in users:
        s["mem_frac"] = s["mem"] / mem_total if mem_total else 0.0
        s["ram"] = ram.get(s["user"])
        s["gpu_hours"] = hours.get(s["user"], 0.0) if hours is not None else None
    return users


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


def fmt_gib(mib):
    g = mib / 1024
    return f"{g:.1f}G" if g < 9.95 else f"{g:.0f}G"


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

    def __init__(self, rows, gpus, fresh, state, now, args, color, users=(), host=None):
        self.rows, self.gpus, self.fresh, self.state, self.now = rows, gpus, fresh, state, now
        self.args, self.color = args, color
        self.users, self.host = users, host or {}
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

    def users_table(self):
        """What each user holds right now over all GPUs; no lines if there is nobody to list."""
        st, host = self.st, self.host
        if not self.users:
            return []
        multi = len(self.gpus) > 1
        ledger = any(u["gpu_hours"] is not None for u in self.users)
        approx = "" if host.get("exact") else "≈"
        cols = [["USER", 12, False], ["GPU MEMORY", 22, False], ["COMPUTE", 8, True]]
        if multi:
            cols.append(["GPUS", 4, True])
        cols += [["RAM", 7, True], ["RUNNING", 9, True]]
        if ledger:
            cols.append([f"LAST {USAGE_DAYS}D", 11, True])
        over = sum(c[1] for c in cols) + 2 * (len(cols) - 1) - self.cols
        bw = max(3, 11 - max(0, over))      # narrow terminal: shorten the bar
        cols[1][1] = 11 + bw
        out = [st("  ".join(pad(h, w, r) for h, w, r in cols).rstrip(), BOLD)]
        for u in self.users:
            tc = TIER_COLOR[u["tier"]] if u["gpu_job"] else GREY
            star = " ★" if u["user"] == self.me else ""
            name = "unknown" if u["user"] == "?" else u["user"]
            cells = [st(clip(name, 12 - len(star)) + star, tc)]
            if u["gpu_job"]:
                cells.append(pad(fmt_gib(u["mem"]), 5, True) + pad(f"{u['mem_frac']*100:.0f}%", 5, True)
                             + " " + st(bar(u["mem_frac"], bw), tc))
                cells.append(f"{u['util']/100:.1f} GPU" if multi else f"{u['util']:.0f}%")
                if multi:
                    cells.append(str(u["gpus"]))
            else:
                cells += [st("no GPU job", GREY), ""] + ([""] if multi else [])
            cells.append("—" if u["ram"] is None else approx + fmt_gib(u["ram"]))
            cells.append(st(self.runtime(u), tc) if u["gpu_job"] else "")
            if ledger:
                cells.append(f"{u['gpu_hours']:.1f} GPU·h")
            out.append("  ".join(pad(c, w, r) for c, (_, w, r) in zip(cells, cols)).rstrip())
        free = sum(g["mem_total"] - g["mem_used"] for g in self.gpus)
        total = sum(g["mem_total"] for g in self.gpus)
        line = f"GPU memory free {free/1024:.0f}G of {total/1024:.0f}G"
        if host.get("total"):
            line += (f" · system RAM {(host['total'] - host['available'])/1024:.0f}G"
                     f" of {host['total']/1024:.0f}G used")
        out.append(st(line, GREY))
        notes = []
        if approx and any(u["ram"] is not None for u in self.users):
            notes.append("≈ RAM counts shared pages twice" + ("" if self.fresh else " (recorder not running)"))
        if any(g.get("util_by") == "memory" and len(self.users_of[g["index"]]) > 1 for g in self.gpus):
            notes.append("compute split by memory (no per-process figure)")
        if notes:
            out.append(st(" · ".join(notes), GREY))
        return out + [""]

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
            if len(users) > 1:
                body.append(st("  " + clip(f"{fmt_gib(r['mem'])} mem · {r['util']:.0f}% compute", c - 2), GREY))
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
    # one or two tiles are narrower than the header's own text
    out = v.header(max(grid_w, min(v.cols, 76))) + [""]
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
    out += v.users_table()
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
            if len(users) > 1:
                note = pad(f"{fmt_gib(r['mem'])} {r['util']:.0f}%", 9) + "  " + note
            if g["state"] == "held":
                note += st(f"  · 0% for {fmt_dur(g['no_compute_s'])}", ORANGE)
            if r["tier"] == 3:
                note += st("  · ▲ ok to ask to preempt", RED)
            name = r["user"] + (" ★" if r["user"] == v.me else "")
            lead = cells if k == 0 else [" " * w for w in widths[:ngpu]]
            out.append("  ".join(lead + [pad(st(name, tc), 12), pad(st(v.runtime(r), tc), 9), note]))
    out.append("")
    out += v.users_table()
    out += v.footer()
    if v.args.verbose:
        out += [""] + v.processes()
    return "\n".join(out)


def to_json(rows, gpus, fresh, now, users=(), host=None):
    host = host or {}
    tiers = ["ok", "long", "longer", "preempt"]
    res = {"time": now, "host": os.uname().nodename, "history": fresh, "gpus": []}
    for g in gpus:
        on_gpu = [{"user": r["user"], "fullname": r["fullname"], "running_s": r["runtime"],
                   "tier": tiers[r["tier"]], "job": r["cmd"],
                   "mem_mib": r["mem"], "util": r["util"],
                   "pids": [p["pid"] for p in r["procs"]]} for r in rows
                  if r["gpu"] is g and r["user"] is not None]
        res["gpus"].append({k: g[k] for k in ("index", "uuid", "name", "state", "util", "mem_used",
                                              "mem_total", "temp", "power", "idle_s", "no_compute_s", "last_users", "util_raw")}
                           | {"util_by": g.get("util_by"), "users": on_gpu})
    res["memory"] = {"total_mib": host.get("total"), "available_mib": host.get("available"),
                     "per_user_exact": bool(host.get("exact"))}
    res["users"] = [{"user": u["user"], "fullname": u["fullname"], "gpu_job": u["gpu_job"],
                     "gpus": u["gpus"], "gpu_mem_mib": u["mem"], "gpu_mem_frac": round(u["mem_frac"], 4),
                     "util": u["util"], "ram_mib": u["ram"], "running_s": u["runtime"],
                     "tier": tiers[u["tier"]],
                     "gpu_hours_30d": None if u["gpu_hours"] is None else round(u["gpu_hours"], 3)}
                    for u in users]
    return json.dumps(res, indent=2)


def render_usage(rep, st, me, only=None, show_days=False):
    out = [st(rep["host"], BOLD) + st(f" · GPU usage {rep['from'] or '?'} → {rep['to']}", GREY)]
    if rep["ledger_since"] and rep["from"] and rep["ledger_since"] > rep["from"]:
        out.append(st(f"the ledger starts on {rep['ledger_since']}: nothing was recorded before that", YELLOW))
    out.append("")
    cols = [("USER", 12, False), ("GPU-HOURS", 9, True), ("SHARE", 15, False), ("VS FAIR", 9, True),
            ("MEMORY", 8, True), ("COMPUTE", 8, True), ("HELD IDLE", 9, True), ("AVG RAM", 7, True),
            ("ON GPU", 7, True)]
    out.append(st("  ".join(pad(h, w, r) for h, w, r in cols).rstrip(), BOLD))
    shown = [u for u in rep["users"] if not only or u["user"] == only]
    for u in shown:
        star = " ★" if u["user"] == me else ""
        name = "unknown" if u["user"] == "?" else u["user"]
        cells = [st(clip(name, 12 - len(star)) + star, BOLD if u["person"] else GREY), f"{u['gpu_hours']:.1f}"]
        if u["share"] is None:
            cells += [st("—", GREY), st("—", GREY)]
        else:
            cells.append(pad(f"{u['share']:.0f}%", 4, True) + " " + st(bar(u["share"] / 100, 10), BLUE))
            cells.append(st(f"{u['vs_fair']:+.1f} pp", LRED if u["vs_fair"] > 0 else GREEN))
        cells += [f"{u['mem_hours']:.1f}", f"{u['util_hours']:.1f}", f"{u['idle_hours']:.1f}",
                  "—" if u["avg_ram_gib"] is None else fmt_gib(u["avg_ram_gib"] * 1024),
                  fmt_dur(u["on_gpu_hours"] * 3600)]
        out.append("  ".join(pad(c, w, r) for c, (_, w, r) in zip(cells, cols)).rstrip())
    if not shown:
        out.append(st("(no usage recorded in this period)", GREY))
    out.append("")
    if rep["priority"]:
        n = len(rep["priority"])
        out.append(f"fair share with {n} {'person' if n == 1 else 'people'}: {rep['fair_share']:.1f}% each")
        out.append("priority, least used first: " + " → ".join(rep["priority"]))
    lost = sum(u["gpu_hours"] for u in rep["users"] if not u["person"])
    if lost >= 0.05:
        out.append(st(f"{lost:.1f} GPU·h by root or unknown owners cannot be charged to a person "
                      f"(containers started as root?)", YELLOW))
    if show_days:
        out += ["", st("charged GPU·h per day", BOLD)]
        for day, users in rep["days"].items():
            parts = [f"{u} {h:.1f}" for u, h in sorted(users.items(), key=lambda kv: (-kv[1], kv[0]))
                     if not only or u == only]
            out.append(f"{day}  " + (" · ".join(parts) if parts else st("—", GREY)))
    out.append("")
    if rep["charge"] == "whole":
        out.append(st("1 GPU·h = one whole GPU for one hour. Every GPU with a process on it is charged in full; "
                      "users sharing a GPU split it by max(memory share, compute share).", GREY))
        out.append(st(f"MEMORY and COMPUTE are GPU-hours by that measure alone. HELD IDLE: charged while "
                      f"computing below {UTIL_ACTIVE}%.", GREY))
    else:
        out.append(st("1 GPU·h = one whole GPU for one hour. Charged per sample: time × max(share of the "
                      "GPU's memory held, share of its compute used).", GREY))
        out.append(st(f"MEMORY, COMPUTE and HELD IDLE (memory held with compute below {UTIL_ACTIVE}%) "
                      f"are those hours by each measure alone.", GREY))
    return "\n".join(out)


# ---------------------------------------------------------------- main


def main():
    argv = sys.argv[1:]
    cmd = argv.pop(0) if argv and argv[0] in ("free", "record", "status", "usage") else "status"

    if cmd == "record":
        ap = argparse.ArgumentParser(prog="gpuwho record",
                                     description="sample GPUs, keep history and the usage ledger")
        ap.add_argument("--state", default=STATE_PATH, help=f"state file (default {STATE_PATH})")
        ap.add_argument("--usage", default=None, metavar="PATH",
                        help="usage ledger (default $GPUWHO_USAGE, else usage.json next to the state file)")
        ap.add_argument("--interval", type=float, default=RECORD_INTERVAL_S)
        a = ap.parse_args(argv)
        record(a.state, a.interval, a.usage)
        return 0

    if cmd == "usage":
        ap = argparse.ArgumentParser(
            prog="gpuwho usage", description="GPU-hours per user from the permanent ledger. "
            "1 GPU-hour is one whole GPU for one hour; see GPUWHO_CHARGE in gpuwho -h.")
        ap.add_argument("--since", default=f"{USAGE_DAYS}d", metavar="WHEN",
                        help=f"period: Nd (last N days), today, all or YYYY-MM-DD (default {USAGE_DAYS}d)")
        ap.add_argument("-u", "--user", help="only show this user")
        ap.add_argument("--users", default="", metavar="A,B,C",
                        help="people to include even if they have no usage")
        ap.add_argument("--days", action="store_true", help="also list charged GPU-hours per day")
        ap.add_argument("--json", action="store_true", help="JSON output")
        ap.add_argument("--file", default=USAGE_PATH, metavar="PATH", help=f"ledger (default {USAGE_PATH})")
        ap.add_argument("--color", choices=["auto", "always", "never"], default="auto")
        a = ap.parse_args(argv)
        now = time.time()
        try:
            start = since_day(a.since, now)
        except (ValueError, OverflowError, OSError):
            ap.error(f"bad --since value {a.since!r}: use e.g. 30d, 7d, today, all or 2026-01-31")
        usage = load_usage(a.file)
        if usage is None:
            print(f"gpuwho usage: no usage ledger at {a.file} yet (is the gpuwho-recorder service running?)",
                  file=sys.stderr if a.json else sys.stdout)
            return 0
        extra = [u for u in a.users.split(",") if u.strip()] + ([a.user] if a.user else [])
        rep = usage_report(usage, start, now, [u.strip() for u in extra])
        if a.json:
            r3 = lambda x: round(x, 3) if isinstance(x, float) else x
            rep["users"] = {u["user"]: {k: r3(x) for k, x in u.items() if k != "user"}
                            for u in rep["users"] if not a.user or u["user"] == a.user}
            rep["fair_share"] = r3(rep["fair_share"])
            if a.days:
                rep["days"] = {d: {u: r3(h) for u, h in us.items()} for d, us in rep["days"].items()}
            else:
                del rep["days"]
            print(json.dumps(rep, indent=2))
            return 0
        color = a.color == "always" or (a.color == "auto" and sys.stdout.isatty()
                                        and "NO_COLOR" not in os.environ)
        print(render_usage(rep, Style(color), pwd.getpwuid(os.getuid()).pw_name, a.user, a.days))
        return 0

    if cmd == "free":
        ap = argparse.ArgumentParser(prog="gpuwho free",
                                     description="print comma-separated free GPU ids (exit 1 if fewer than N)")
        ap.add_argument("-n", type=int, default=None, help="number of GPUs wanted")
        a = ap.parse_args(argv)
        now = time.time()
        gpus = snapshot(per_process=False)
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
                                 epilog="other commands: gpuwho free [-n N], gpuwho usage, gpuwho record",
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
        # the recorder runs as root and so has exact RAM per user; without it, do what we can
        host = state.get("host") if fresh else None
        if not host:
            host = host_memory(exact=os.geteuid() == 0)
        users = summarize_users(rows, gpus, host, load_usage(), now)
        if args.json:
            return to_json(rows, gpus, fresh, now, users, host)
        view = View(rows, gpus, fresh, state, now, args, color, users, host)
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
