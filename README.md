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
gpuwho record           sampling loop that keeps usage history (run as a service)
```

## Install

Requires Python 3 and `nvidia-smi`.

```
sudo install -m 755 gpuwho.py /usr/local/bin/gpuwho
sudo install -m 644 gpuwho-recorder.service /etc/systemd/system/
sudo systemctl enable --now gpuwho-recorder
```

The recorder keeps the history needed for idle times and "no compute for X". Without it, `gpuwho` still shows running jobs.

## Environment

| Variable | Meaning | Default |
|---|---|---|
| `GPUWHO_STATE` | state file | `/var/lib/gpuwho/state.json` |
| `GPUWHO_TIERS` | minutes for the yellow, light-red, red tiers | `20,45,90` |
| `GPUWHO_NVIDIA_SMI` | `nvidia-smi` binary to call | `nvidia-smi` |
| `NO_COLOR` | disable colors | unset |
