# gpuwho

Shows who is using which GPU on a shared machine, and for how long.

## Usage

```
gpuwho                  status board, one tile per GPU (default)
gpuwho -t               compact table instead of tiles
gpuwho -w [SECS]        refresh continuously
gpuwho -v               also list every process
gpuwho -u USER | --me   only show GPUs used by USER / by you
gpuwho --json           machine-readable output
gpuwho free [-n N]      print free GPU ids, e.g. CUDA_VISIBLE_DEVICES=$(gpuwho free -n 2)
gpuwho usage            GPU-hours per user from the permanent ledger
gpuwho record           sampling loop that keeps usage history (run as a service)
```

## Who holds what

Below the GPUs the board lists every user once, summed over all GPUs: GPU memory, GPU compute,
system RAM, how long they have been running and their GPU-hours of the last 30 days.

```
USER          GPU MEMORY               COMPUTE      RAM    RUNNING     LAST 30D
alice          117G  47% █████░░░░░░       62%      85G      2h10m  312.4 GPU·h
bob             60G  24% ███░░░░░░░░       30%      12G        35m   95.0 GPU·h
GPU memory free 45G of 251G · system RAM 110G of 494G used
```

- GPU MEMORY is a share of all GPU memory in the machine.
- COMPUTE is per process, from `nvidia-smi pmon`. Where pmon gives no figure, the GPU's
  utilization is split between its processes by memory held, and a footnote says so.
  On a machine with several GPUs it reads `1.4 GPU` and a GPUS column is added.
- RAM is system memory, separate from GPU memory. The recorder (root) counts shared pages once.
  Without a running recorder the values are marked `≈` and count shared pages once per process.
- Users without a GPU job are listed too when they hold 5 % or more of the system RAM.

When several users share one GPU, each of them also gets a `117G mem · 62% compute` line there.

## GPU-hours ledger

The recorder keeps a permanent record of GPU-hours per user and day in `usage.json` next to the
state file (`/var/lib/gpuwho/usage.json`). It is never trimmed. One GPU-hour is one whole GPU for
one hour. What a user holds of a GPU is

```
max(share of that GPU's memory held, share of its compute used)
```

How that is charged depends on the machine (`GPUWHO_CHARGE`):

- **Several GPUs** (`whole`, e.g. nslrack38): every GPU with a process on it is charged in full.
  Holding 10 GPUs for an hour is 10 GPU-hours, however full they are. When several people are on
  the same GPU, its hour is split between them by what they hold of it.
- **One GPU** (`share`, e.g. nslrack39), shared by several people at the same time: each user is
  charged only what they hold of it, every sample.

The rule is the same for everyone on a machine. Memory-hours, compute-hours, "held idle" (time
held while computing below 5 %), time on a GPU and system RAM are recorded as well.

```
gpuwho usage                    last 30 days
gpuwho usage --since 7d         also: today, all, YYYY-MM-DD
gpuwho usage --days             add charged GPU-hours per day
gpuwho usage -u USER            one user
gpuwho usage --users a,b,c      include these people even if they used nothing
gpuwho usage --json             machine-readable
gpuwho usage --file PATH        read another ledger
```

It prints each person's share, how far that is above or below the fair share (100 % divided by
the number of people listed) and the priority order, least used first. Listed is everybody who
was ever on a GPU according to the ledger, also with nothing in the period asked for. `root`, unknown owners
and UIDs without a name are not people: they are listed last and take no part in the shares.

Limits:

- A process is charged to the Unix user that owns it. A container started as root shows up as
  `root`. Start containers with `docker run --user $(id -u):$(id -g)`.
- The ledger is a root-owned file. Anyone with sudo can edit it.
- Time when the recorder was not running is charged to nobody.
- A ledger that cannot be parsed is renamed to `usage.json.unreadable-<timestamp>` and a new one
  is started. It is never overwritten.

## Install

Requires Python 3 and `nvidia-smi`.

```
sudo install -m 755 gpuwho.py /usr/local/bin/gpuwho
sudo install -m 644 gpuwho-recorder.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now gpuwho-recorder
```

The recorder keeps the history needed for idle times and "no compute for X", and the GPU-hours ledger. Without it, `gpuwho` still shows running jobs. After an upgrade, restart it: `sudo systemctl restart gpuwho-recorder`.

## Environment

| Variable | Meaning | Default |
|---|---|---|
| `GPUWHO_STATE` | state file | `/var/lib/gpuwho/state.json` |
| `GPUWHO_USAGE` | usage ledger | `usage.json` next to the state file |
| `GPUWHO_CHARGE` | how the ledger charges a GPU: `whole`, `share` or `auto` (whole with several GPUs, share with one) | `auto` |
| `GPUWHO_TIERS` | minutes for the yellow, light-red, red tiers | `20,45,90` |
| `GPUWHO_NVIDIA_SMI` | `nvidia-smi` binary to call | `nvidia-smi` |
| `NO_COLOR` | disable colors | unset |
