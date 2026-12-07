"""Container startup watchdog. The provider injects this pod's own ID and scoped credential."""

import json
import math
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def actual_rate(info, disk_hourly):
    """RunPod v2 reports hourly compute as cost; runpodctl also exposes costPerHr."""
    rates = [float(info[k]) for k in ("cost", "costPerHr") if info.get(k) is not None]
    if not rates or not all(math.isfinite(v) and v > 0 for v in rates):
        raise ValueError("missing or invalid actual billing rate")
    return max(rates) + disk_hourly


def main(marker_dir=Path("/tmp")):
    pod = os.environ["RUNPOD_POD_ID"]
    token = os.environ["RUNPOD_API_KEY"]
    url = "https://api.runpod.io/v2/pods/" + pod
    headers = {"Authorization": "Bearer " + token}
    # At startup the deadline was embedded in the billable creation request.
    deadline = float(os.environ["S2_DELETE_BY"])
    start = float(os.environ["S2_REQUEST_START"])
    budget = float(os.environ["S2_REMAINING_USD"])
    ceiling = float(os.environ["S2_RATE_CEILING"])
    disk = float(os.environ["S2_DISK_HOURLY"])
    next_lookup = 0.0
    while time.time() < deadline:
        if time.time() >= next_lookup:
            try:
                with urlopen(Request(url, headers=headers), timeout=5) as response:
                    info = json.load(response)
                if info["id"] == pod and info["name"] == os.environ["S2_REQUEST_NAME"]:
                    try:
                        rate = actual_rate(info, disk)
                    except ValueError:
                        break
                    deadline = min(deadline, start + budget * 3600 / rate - 50)
                    if rate > ceiling or time.time() >= deadline:
                        break
                    (marker_dir / "stage2-budget-guard").write_text(pod)
                    next_lookup = time.time() + 30
            except (OSError, ValueError, KeyError):
                pass
        updated = marker_dir / "stage2-delete-by"
        if updated.exists():
            deadline = min(deadline, float(updated.read_text()))
        time.sleep(max(0, min(5, deadline - time.time())))
    while True:
        try:
            with urlopen(Request(url, headers=headers), timeout=5) as response:
                info = json.load(response)
            if (
                info.get("id") != pod
                or info.get("name") != os.environ["S2_REQUEST_NAME"]
            ):
                raise RuntimeError("pod identity changed before deadline deletion")
            with urlopen(
                Request(url, method="DELETE", headers=headers), timeout=8
            ) as response:
                if 200 <= response.status < 300:
                    return
        except HTTPError as e:
            if e.code == 404:
                return
        except OSError:
            pass
        time.sleep(2)


if __name__ == "__main__":
    main()
