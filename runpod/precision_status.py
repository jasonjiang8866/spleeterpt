"""Fixed, non-sensitive stages shared by the precision subprocess, HTTP service and runner."""

# The service owns the boot stages. Only the actual study subprocess may signal
# readiness, after it has checked its environment, mount, CUDA runtime and fixtures.
PREFLIGHT = "check-environment"
BOOT = ("install-uv", "create-venv", "install-torch", "install-study", "check-deps", "start-study")
READY = "await-input"
CUDA_CHECKS = (
    "cuda-torch",
    "cuda-runtime",
    "cuda-available",
    "cuda-target",
    "cuda-count",
    "cuda-name",
    "cuda-capability",
    "cuda-memory",
    "cuda-target-mismatch",
    "cuda-count-mismatch",
    "cuda-name-mismatch",
    "cuda-capability-mismatch",
    "cuda-memory-mismatch",
    "cuda-driver",
    "cuda-driver-missing",
    "cuda-driver-timeout",
    "cuda-driver-exit",
    "cuda-driver-empty",
)
STUDY = (
    "environment",
    "snapshot",
    "snapshot-provenance",
    "snapshot-manifest",
    "snapshot-receipt",
    "snapshot-digest",
    "imports",
    "cuda",
    *CUDA_CHECKS,
    "workspace",
    "policy-tests",
    "graph",
    "weights",
    READY,
    "verify-input",
    "measure",
    "verify-report",
    "publish",
)
STAGES = frozenset((*BOOT, *STUDY, PREFLIGHT, "starting", "unknown"))
CONFLICTS = frozenset(("worker-stopped", "not-ready", "slot-closed", "bad-length", "wrong-offset"))


def stage(value):
    return value if isinstance(value, str) and value in STAGES else "unknown"


def mark(root, value):
    """Atomic handoff on the ephemeral local disk. Never touch the shared mount."""
    if value not in STUDY:
        raise ValueError("Unrecognized study stage")
    path = root / "precision.stage"
    tmp = path.with_suffix(".next")
    with tmp.open("x", encoding="ascii") as out:
        out.write(value)
    tmp.replace(path)


def current(root, result):
    boot = stage(result.get("precision_boot", "starting"))
    if boot != "start-study":
        return boot if boot in BOOT or boot in {"starting", PREFLIGHT} else "unknown"
    try:
        with (root / "precision.stage").open("rb") as f:
            value = f.read(40).decode("ascii")
    except FileNotFoundError:
        return boot
    except (OSError, UnicodeError):
        return "unknown"
    return value if value in STUDY else "unknown"


# The classifier runs only on a setup command's local output. Never transport a log,
# a URL, a filename, an exception string or arbitrary HTTP response text.
SIGNALS = {
    "disk-full": ("no space left on device", "disk quota exceeded"),
    "network": ("timed out", "connection reset", "network is unreachable", "failed to download"),
    "resolver": ("no solution found", "no matching distribution", "incompatible dependencies"),
    "missing-module": ("modulenotfounderror:",),
    "oom": ("cuda out of memory", "out of memory"),
}


def classify(log):
    try:
        with log.open("rb") as src:
            src.seek(max(0, log.stat().st_size - 16384))
            tail = src.read(16384).decode("utf-8", "replace").lower()
    except OSError:
        return "unknown"
    for name, patterns in SIGNALS.items():
        if any(pattern in tail for pattern in patterns):
            return name
    return "unknown"


FAILURE_SIGNALS = frozenset(
    {
        *SIGNALS,
        *CUDA_CHECKS,
        "env-credentials",
        "env-profile",
        "env-numerics",
        "env-gpu",
        "env-revision",
        "env-experiment",
        "env-pod",
        "env-volume",
        "env-lease",
        "env-timeout",
    }
)


def failure(value):
    return value if isinstance(value, str) and value in FAILURE_SIGNALS else "unknown"
