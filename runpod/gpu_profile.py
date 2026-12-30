"""Explicit GPU identities and experiment-specific rate limits."""

ADA = "NVIDIA GeForce RTX 4090"
ADA_BLOCK6_RATE_CAP = 0.90
RTX5090 = "NVIDIA GeForce RTX 5090"
BLACKWELL = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
MIG24 = BLACKWELL + " MIG 1g.24gb"


def profile(task):
    return (MIG24, 0.69) if task in {"bn", "frozen"} else (ADA, 1.0)


class GPUProfileMismatch(ValueError):
    """Identify the rejected field without including device or provider data."""

    def __init__(self, field):
        self.field = field
        super().__init__(f"Unexpected GPU {field}")


def validate_runtime(runtime, expected, *, synthesis=False):
    if expected not in {ADA, MIG24} and not (synthesis and expected == RTX5090):
        raise ValueError("Unapproved GPU profile")
    if runtime.get("requested_gpu") != expected:
        raise GPUProfileMismatch("target")
    if runtime.get("device_count") != 1:
        raise GPUProfileMismatch("count")
    names = {BLACKWELL, MIG24} if expected == MIG24 else {expected}
    capability = [8, 9] if expected == ADA else [12, 0]
    if runtime.get("name") not in names:
        raise GPUProfileMismatch("name")
    if runtime.get("capability") != capability:
        raise GPUProfileMismatch("capability")
    memory = runtime.get("total_memory_bytes", 0)
    low, high = (30, 33) if expected == RTX5090 else (22, 25)
    if (
        isinstance(memory, bool)
        or not isinstance(memory, int)
        or not low * 1024**3 <= memory <= high * 1024**3
    ):
        raise GPUProfileMismatch("memory")


def baseline_tolerance(expected):
    if expected not in {ADA, MIG24}:
        raise ValueError("Unapproved GPU profile")
    # Absolute dB tolerance, fixed before running on a different architecture.
    return 1e-3 if expected == MIG24 else 1e-5
