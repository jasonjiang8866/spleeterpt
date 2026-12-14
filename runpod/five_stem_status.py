"""Read-only, allowlisted status for this repository's active five-stem worker."""

import http.client
import json
import math
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from benchmark_preflight import ReadOnly
from control import (
    API,
    NoRedirect,
    Runpod,
    identity,
    managed_identity,
    request,
    require_safe_mounts,
)
from gpu_profile import ADA, MIG24
from worker import PROGRESS

# Only these labels can leave the runner. Both streams can contain command lines.
EVENTS = (
    ("disk-full", ("no space left on device",)),
    ("oom", ("out of memory", "oomkilled")),
    (
        "image-pull-failed",
        ("error pulling", "failed to pull", "manifest unknown", "pull access denied"),
    ),
    ("mount-failed", ("mount failed", "failed to mount")),
    (
        "git-failed",
        (
            "fatal: unable to access",
            "fatal: could not read from remote",
            "fatal: repository",
            "fatal: early eof",
        ),
    ),
    ("process-fatal", ("fatal:",)),
    (
        "container-failed",
        ("error starting container", "failed to start container", "exec format error"),
    ),
    ("image-pull", ("pulling", "extracting", "download complete")),
    ("container-start", ("start container", "container started", "starting container")),
    ("git-clone", ("cloning into",)),
)


STARTUP_DEADLINE_SECONDS = 8
STARTUP_SOCKET_TIMEOUT_SECONDS = 4
STARTUP_MAX_BYTES = 128 * 1024
STARTUP_MAX_LINE_BYTES = 8192


@contextmanager
def _startup_opener(deadline):
    """Abort the connected socket at the deadline, even inside a blocking readline."""
    timers = []

    class DeadlineHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
        def do_open(self, http_class, req, **kwargs):
            class Connection(http_class):
                def connect(self):
                    super().connect()
                    sock = self.sock

                    def abort():
                        try:
                            # Bypass SSLSocket.shutdown's mutation of TLS state.
                            socket.socket.shutdown(sock, socket.SHUT_RDWR)
                        except OSError:
                            pass  # The response may already have closed the socket.

                    timer = threading.Timer(max(0, deadline - time.monotonic()), abort)
                    timer.daemon = True
                    timers.append(timer)
                    timer.start()

            return super().do_open(Connection, req, **kwargs)

    try:
        yield urllib.request.build_opener(NoRedirect, DeadlineHandler())
    finally:
        for timer in timers:
            timer.cancel()
            timer.join()


def startup_events(pod_id, key):
    """Read a bounded SSE backfill from the provider for an already ownership-checked Pod."""
    if not re.fullmatch(r"[a-zA-Z0-9]+", pod_id):
        raise ValueError("Invalid Pod ID")
    req = urllib.request.Request(
        f"{API}/pods/{pod_id}/logs?tail=100",
        headers={"Authorization": "Bearer " + key, "Accept": "text/event-stream"},
    )
    categories = {}
    total = 0
    deadline = time.monotonic() + STARTUP_DEADLINE_SECONDS
    discarding = False
    try:
        with (
            _startup_opener(deadline) as opener,
            opener.open(req, timeout=STARTUP_SOCKET_TIMEOUT_SECONDS) as response,
        ):
            if time.monotonic() >= deadline:
                raise TimeoutError
            if response.headers.get_content_type() != "text/event-stream":
                return {"status": "unexpected-content-type"}
            while total < STARTUP_MAX_BYTES:
                if time.monotonic() >= deadline:
                    raise TimeoutError
                limit = min(STARTUP_MAX_LINE_BYTES, STARTUP_MAX_BYTES - total)
                line = response.readline(limit)
                if time.monotonic() >= deadline:
                    raise TimeoutError
                if not line:
                    if discarding or response.length not in (None, 0):
                        raise http.client.IncompleteRead(b"")
                    break
                total += len(line)
                if not line.endswith(b"\n"):
                    if len(line) < limit:
                        raise http.client.IncompleteRead(b"")
                    discarding = True
                    continue
                if discarding:
                    discarding = False
                    continue
                if not line.startswith(b"data:"):
                    continue
                try:
                    event = json.loads(line[5:])
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(event, dict) or event.get("source") not in (
                    "system",
                    "container",
                ):
                    continue
                message = event.get("line")
                if not isinstance(message, str):
                    continue
                message = message.lower()
                for label, fragments in EVENTS:
                    if any(fragment in message for fragment in fragments):
                        categories[label] = categories.get(label, 0) + 1
                        break
    except urllib.error.HTTPError as error:
        error.close()
        if time.monotonic() < deadline:
            return {"status": f"http-{error.code}"}
        return {"status": "timeout", "category_counts": categories}
    except (OSError, http.client.HTTPException) as error:
        timed_out = (
            time.monotonic() >= deadline
            or isinstance(error, TimeoutError)
            or isinstance(getattr(error, "reason", None), TimeoutError)
        )
        return {"status": "timeout" if timed_out else "unavailable", "category_counts": categories}
    return {"status": "read", "category_counts": categories}


def observe(api, repo, repo_id):
    inventory = ReadOnly(api)
    rows = []
    for pod in inventory.pods():
        if not managed_identity(pod, repo, repo_id):
            continue
        # Read-only status can use a partial inventory. Cleanup requires explicit mounts.
        if "mounts" in pod:
            require_safe_mounts(pod)
        env = pod.get("env", {})
        if env.get("SPT_BENCHMARK_PROFILE") != "five-stem":
            continue
        pod_id = pod.get("id", "")
        sha = env.get("SPT_COMMIT", "")
        if not re.fullmatch(r"[a-zA-Z0-9]+", pod_id) or not re.fullmatch(r"[a-f0-9]{40}", sha):
            raise ValueError("Invalid experiment identity")
        rate = pod.get("cost")
        row = {
            "pod_id": pod_id,
            "source_commit": sha,
            "gpu": env.get("SPT_GPU_ID") if env.get("SPT_GPU_ID") in {MIG24, ADA} else "unknown",
            "rate_usd_per_hour": rate
            if not isinstance(rate, bool) and isinstance(rate, (int, float)) and math.isfinite(rate)
            else None,
            "worker_status": "unreachable",
        }
        try:
            result = request(
                f"https://{pod_id}-8888.proxy.runpod.net/result",
                token=env["SPT_RESULT_TOKEN"],
            )
        except (KeyError, RuntimeError) as error:
            http = re.fullmatch(r"HTTP ([1-5][0-9]{2}) from remote service(?: \(.*\))?", str(error))
            row["proxy_error"] = "http-" + http[1] if http else "unavailable"
            row["startup_events"] = startup_events(pod_id, api.key)
            rows.append(row)
            continue
        if result.get("status") in {"running", "passed", "failed"}:
            row["worker_status"] = result["status"]
        phase, progress = result.get("phase"), result.get("progress")
        if isinstance(phase, str) and re.fullmatch(r"benchmark: command \d+/\d+", phase):
            row["phase"] = phase
        if isinstance(progress, str) and PROGRESS.fullmatch(progress):
            row["progress"] = progress
        rows.append(row)
    return {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "pods": rows,
    }


if __name__ == "__main__":
    try:
        report = observe(Runpod(), *identity())
        destination = Path("runpod-results/five-stem-status.json")
        destination.parent.mkdir(exist_ok=True)
        destination.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    except Exception as error:  # noqa: BLE001 -- never echo provider payloads
        print(f"ERROR: {type(error).__name__}; read-only status incomplete")
        raise SystemExit(1) from None
