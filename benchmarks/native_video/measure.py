"""Wrap one local launcher. Sample total device memory and process-tree RSS."""

import json
import resource
import subprocess
import sys
import time
from pathlib import Path

start = time.monotonic()
proc = subprocess.Popen(sys.argv[1:])
peak = rss = samples = 0
while proc.poll() is None:
    used = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    peak = max(peak, *map(int, used.split()))
    processes = {}
    for path in Path("/proc").glob("[0-9]*/status"):
        try:
            fields = dict(
                line.split(":", 1)
                for line in path.read_text().splitlines()
                if ":" in line
            )
            processes[int(path.parent.name)] = (
                int(fields["PPid"]),
                int(fields.get("VmRSS", "0").split()[0]),
            )
        except (OSError, KeyError):
            pass
    ids = {proc.pid}
    while (
        extra := {pid for pid, (parent, _) in processes.items() if parent in ids} - ids
    ):
        ids.update(extra)
    rss = max(rss, sum(processes[i][1] for i in ids if i in processes))
    samples += 1
    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
print(
    "METRIC "
    + json.dumps(
        {
            "wall_s": time.monotonic() - start,
            "cpu_s": usage.ru_utime + usage.ru_stime,
            "rss_mib": rss / 1024,
            "device_mib": peak,
            "samples": samples,
        }
    )
)
sys.exit(proc.returncode)
