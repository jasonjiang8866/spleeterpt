"""Serve a token-protected, bounded result over the Runpod HTTPS proxy."""

import base64
import hashlib
import hmac
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from gpu_profile import ADA, MIG24
from precision_status import (
    BOOT,
    CONFLICTS,
    CUDA_CHECKS,
    PREFLIGHT,
    READY,
    classify,
    current,
    failure,
)

RESULT = {"status": "running"}
TOKEN = os.environ.get("SPT_RESULT_TOKEN", "")
RESTORE_LOCK = threading.Lock()
EXPORT_FILE = Path("/workspace/checkpoint.tar")
RESTORE_FILE = Path("/workspace/restore.tar")


PROGRESS = re.compile(
    r"(?:Progress: (?:benchmark (?:official_converted|htdemucs|official_2stems|melband_kim) songs \d+/(?:1|10)|convergence (?:official_converted|lr1e5_step(?:90|450|900)|lr3e6_step(?:90|450|900)) songs \d+/10|convergence (?:lr1e5|lr3e6) step (?:90|450|900) complete|training arm (?:normal|frozen) complete|global input files \d+/\d+|archive chunks \d+/\d+|verifying audio \d+/100|evaluated validation songs \d+/10)|Prepared training-pool track \d+/100|Durable checkpoint committed: step \d+)"
)


def progress(path=Path("/workspace/smoke.log")):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 65536))
            lines = stream.read(65536).decode(errors="replace").splitlines()
        return next((line for line in reversed(lines) if PROGRESS.fullmatch(line)), None)
    except OSError:
        return None


def relay_role():
    """Malformed relay settings must never fall back to a controller upload."""
    env = os.environ
    if "SPT_RELAY_COMMITMENT" not in env:
        return None
    gpu = env.get("SPT_GPU_ID")
    if (
        env.get("SPT_TASK") != "benchmark"
        or env.get("SPT_BENCHMARK_PROFILE") != "paired"
        or env.get("SPT_PRECISION_PAIR") != "true"
        or not re.fullmatch(r"[0-9a-f]{64}", env["SPT_RELAY_COMMITMENT"])
        or not re.fullmatch(r"[0-9]+-1", env.get("SPT_EXPERIMENT", ""))
        or not re.fullmatch(r"[0-9a-f]{40}", env.get("SPT_COMMIT", ""))
        or gpu not in (ADA, MIG24)
        or (
            gpu == MIG24
            and not re.fullmatch(r"[0-9a-f]{64}", env.get("SPT_RELAY_IDENTITY_SHA256", ""))
        )
    ):
        raise ValueError("Invalid precision relay configuration")
    return gpu


def upload_complete():
    return RESTORE_FILE.with_name("precision-uploaded")


def authorized(headers, *, upload=False):
    value = headers.get("Authorization", "")
    if not TOKEN or not value.isascii():
        return False
    if upload:
        match = re.fullmatch(r"Bearer ([0-9a-f]{64})", value)
        return match is not None and hmac.compare_digest(
            hashlib.sha256(match[1].encode("ascii")).hexdigest(),
            os.environ["SPT_RELAY_COMMITMENT"],
        )
    return hmac.compare_digest(value, "Bearer " + TOKEN)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            relay = relay_role()
        except ValueError:
            relay = None
        if self.path == "/ready-upload" and relay == ADA:
            if (
                not TOKEN
                or RESULT.get("status") != "running"
                or current(RESTORE_FILE.parent, RESULT) != READY
                or upload_complete().exists()
                or RESTORE_FILE.exists()
                or RESTORE_FILE.with_suffix(".part").exists()
            ):
                self.send_error(409)
                return
            data = json.dumps(
                {
                    "commitment": os.environ["SPT_RELAY_COMMITMENT"],
                    "experiment": os.environ["SPT_EXPERIMENT"],
                    "commit": os.environ["SPT_COMMIT"],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if not authorized(self.headers):
            self.send_error(401)
            return
        route = urllib.parse.urlsplit(self.path)
        if route.path == "/checkpoint":
            from transfer import PROBE_BYTES

            query = urllib.parse.parse_qs(route.query)
            try:
                if set(query) - {"offset", "length", "probe"} or any(
                    len(v) != 1 for v in query.values()
                ):
                    raise ValueError("Unexpected chunk query")
                offset, length = int(query["offset"][0]), int(query["length"][0])
                probe = query.get("probe") == ["1"]
                if not probe and (
                    RESULT.get("status") not in {"passed", "failed"} or not EXPORT_FILE.is_file()
                ):
                    self.send_error(404)
                    return
                total = len(PROBE_BYTES) if probe else EXPORT_FILE.stat().st_size
                if not 0 < length <= 4 * 1024 * 1024 or not 0 <= offset < offset + length <= total:
                    raise ValueError("Invalid chunk bounds")
                if probe:
                    chunk = PROBE_BYTES[offset : offset + length]
                else:
                    with EXPORT_FILE.open("rb") as stream:
                        stream.seek(offset)
                        chunk = stream.read(length)
                data = json.dumps(
                    {
                        "offset": offset,
                        "bytes": len(chunk),
                        "sha256": hashlib.sha256(chunk).hexdigest(),
                        "data": base64.b64encode(chunk).decode("ascii"),
                    }
                ).encode()
            except (ValueError, KeyError):
                self.send_error(400)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path != "/result":
            self.send_error(404)
            return
        result = dict(RESULT)
        if relay:
            result["precision_stage"] = current(RESTORE_FILE.parent, result)
            # Keep the top-level CUDA phase stable on failure. The marker is
            # allowlisted independently of all subprocess output and logs.
            if result.get("status") == "failed" and result["precision_stage"] in CUDA_CHECKS:
                result["precision_signal"] = result["precision_stage"]
                result["precision_stage"] = "cuda"
            result.pop("precision_boot", None)
        if relay == ADA and upload_complete().is_file():
            result["precision_uploaded"] = True
        if result.get("status") == "running":
            result["progress"] = progress()
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def conflict(self, reason):
        if reason not in CONFLICTS:
            raise ValueError("Unknown transfer rejection")
        self.send_response(409)
        self.send_header("X-Precision-Conflict", reason)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_PUT(self):
        from recovery_result import MAX_BUNDLE

        try:
            relay = relay_role()
        except ValueError:
            self.send_error(403)
            return
        if not authorized(self.headers, upload=relay == ADA):
            self.send_error(401)
            return
        route = urllib.parse.urlsplit(self.path)
        task = os.environ.get("SPT_TASK")
        paired = task == "benchmark" and os.environ.get("SPT_BENCHMARK_PROFILE") == "paired"
        if route.path != "/restore" or (task != "recovery-resume" and not paired):
            self.send_error(404)
            return
        with RESTORE_LOCK:
            temporary = RESTORE_FILE.with_suffix(".part")
            try:
                if relay and RESULT.get("status") != "running":
                    return self.conflict("worker-stopped")
                if relay and current(RESTORE_FILE.parent, RESULT) != READY:
                    return self.conflict("not-ready")
                if relay and (
                    upload_complete().exists()
                    or temporary.is_symlink()
                    or RESTORE_FILE.is_symlink()
                ):
                    return self.conflict("slot-closed")
                if relay == MIG24:
                    spec = {"bytes": 74, "sha256": os.environ["SPT_RELAY_IDENTITY_SHA256"]}
                elif paired:
                    if os.environ.get("SPT_PRECISION_PAIR") == "true":
                        from precision_transfer import descriptor
                    else:
                        from paired_pcm import descriptor

                    spec = descriptor()
                else:
                    spec = json.loads(os.environ["SPT_RESTORE_DESCRIPTOR"])
                size = int(self.headers.get("Content-Length", "-1"))
                offset = int(urllib.parse.parse_qs(route.query).get("offset", ["0"])[0])
                existing = temporary.stat().st_size if temporary.exists() else 0
                if (
                    not 0 < size <= 8 * 1024 * 1024
                    or not 0 < spec["bytes"] <= MAX_BUNDLE
                    or offset != existing
                    or offset + size > spec["bytes"]
                    or RESTORE_FILE.exists()
                ):
                    if relay:
                        if RESTORE_FILE.exists():
                            return self.conflict("slot-closed")
                        return self.conflict("wrong-offset" if offset != existing else "bad-length")
                    self.send_error(409)
                    return
                self.connection.settimeout(120)
                chunk = self.rfile.read(size)
                if len(chunk) != size:
                    raise ValueError("Short upload")
                with os.fdopen(
                    os.open(temporary, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "ab"
                ) as stream:
                    stream.write(chunk)
                reply = {"received": offset + size}
                if offset + size == spec["bytes"]:
                    h = hashlib.sha256()
                    with temporary.open("rb") as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            h.update(block)
                    if h.hexdigest() != spec["sha256"]:
                        temporary.unlink()
                        raise ValueError("Upload checksum mismatch")
                    os.replace(temporary, RESTORE_FILE)
                    if relay:
                        # The consumer removes the restore slot before it finishes inference.
                        upload_complete().touch(mode=0o600, exist_ok=False)
                    reply["sha256"] = h.hexdigest()
                data = json.dumps(reply).encode()
                self.send_response(201)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (ValueError, OSError):
                self.send_error(400)

    def log_message(self, *args):
        pass


def run():
    global RESULT
    log = Path("/workspace/smoke.log")
    report = Path("/workspace/report.json")
    # Installers and studies need neither the result token nor RunPod's Pod key.
    env = {k: v for k, v in os.environ.items() if k not in {"SPT_RESULT_TOKEN", "RUNPOD_API_KEY"}}
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    boot = "starting"
    try:
        task = os.environ.get("SPT_TASK", "smoke")
        commands = [
            [
                "python",
                "-m",
                "uv",
                "pip",
                "install",
                "--system",
                "--python",
                sys.executable,
                "--no-sources",
                "-e",
                ".",
            ],
            ["python", "runpod/gpu_smoke.py", "--output", str(report)],
        ]
        if task in {
            "quality",
            "finetune",
            "bn",
            "frozen",
            "training",
            "recovery-export",
            "recovery-resume",
            "persistent-prepare",
            "persistent-train",
            "persistent-resume",
        }:
            python = "/workspace/eval-venv/bin/python"
            commands = [
                [
                    "bash",
                    "-lc",
                    "command -v ffmpeg && command -v ffprobe || (apt-get update && apt-get install -y --no-install-recommends ffmpeg)",
                ],
                [
                    "python",
                    "-m",
                    "uv",
                    "venv",
                    "--python",
                    sys.executable,
                    "/workspace/eval-venv",
                ],
                [
                    "python",
                    "-m",
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    python,
                    "--no-sources",
                    "--no-cache-dir",
                    "torch==2.8.0",
                    "--index-url",
                    "https://download.pytorch.org/whl/cu128",
                ],
                [
                    "python",
                    "-m",
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    python,
                    "--no-sources",
                    "--no-cache-dir",
                    "-e",
                    ".[evaluate]",
                    "numpy==2.0.2",
                    "scipy==1.15.3",
                ],
                ["python", "-m", "uv", "pip", "check", "--python", python],
                (
                    [
                        python,
                        "runpod/recovery.py",
                        "--stage",
                        task.split("-", 1)[1],
                        "--output",
                        str(report),
                    ]
                    if task.startswith("recovery-")
                    else (
                        [
                            python,
                            "runpod/persistent.py",
                            "--stage",
                            task.split("-", 1)[1],
                            "--output",
                            str(report),
                        ]
                        if task.startswith("persistent-")
                        else [python, f"runpod/{task}.py", "--output", str(report)]
                    )
                ),
            ]
        elif task == "benchmark":
            python = "/workspace/eval-venv/bin/python"
            commands = [
                [
                    "bash",
                    "-lc",
                    "command -v ffmpeg && command -v ffprobe || (apt-get update && apt-get install -y --no-install-recommends ffmpeg)",
                ],
                [
                    "python",
                    "-m",
                    "uv",
                    "venv",
                    "--python",
                    sys.executable,
                    "/workspace/eval-venv",
                ],
                [
                    "python",
                    "-m",
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    python,
                    "--no-sources",
                    "--no-cache-dir",
                    "torch==2.8.0",
                    "torchaudio==2.8.0",
                    "--index-url",
                    "https://download.pytorch.org/whl/cu128",
                ],
                [
                    "python",
                    "-m",
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    python,
                    "--no-sources",
                    "--no-cache-dir",
                    "-e",
                    ".[evaluate]",
                    "numpy==2.0.2",
                    "scipy==1.15.3",
                    "dora-search==0.1.12",
                    "einops==0.8.1",
                    "julius==0.2.7",
                    "lameenc==1.8.1",
                    "openunmix==1.3.0",
                    "pyyaml==6.0.2",
                    "tqdm==4.67.1",
                ],
                [
                    "python",
                    "-m",
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    python,
                    "--no-sources",
                    "--no-deps",
                    "demucs @ git+https://github.com/facebookresearch/demucs.git@e976d93ecc3865e5757426930257e200846a520a",
                ],
                [python, "runpod/benchmark_dependencies.py"],
                [python, "runpod/benchmark.py", "--output", str(report)],
            ]
            profile = os.environ.get("SPT_BENCHMARK_PROFILE", "four-stem")
            if profile == "vocal":
                commands = commands[:3] + [
                    [
                        "python",
                        "-m",
                        "uv",
                        "pip",
                        "install",
                        "--python",
                        python,
                        "--no-sources",
                        "--no-cache-dir",
                        "-e",
                        ".[evaluate]",
                        "-r",
                        "runpod/roformer-requirements.txt",
                    ],
                    [python, "runpod/roformer_dependencies.py"],
                    [python, "runpod/benchmark.py", "--profile", "vocal", "--output", str(report)],
                ]
            elif profile == "convergence":
                commands = commands[:3] + [
                    [
                        "python",
                        "-m",
                        "uv",
                        "pip",
                        "install",
                        "--python",
                        python,
                        "--no-sources",
                        "--no-cache-dir",
                        "-e",
                        ".[evaluate]",
                        "numpy==2.0.2",
                        "scipy==1.15.3",
                    ],
                    ["python", "-m", "uv", "pip", "check", "--python", python],
                    [python, "runpod/convergence.py", "--output", str(report)],
                ]
            elif profile in {"bounded", "five-stem", "paired", "synthesis"}:
                commands = commands[1:3] + [
                    [
                        "python",
                        "-m",
                        "uv",
                        "pip",
                        "install",
                        "--python",
                        python,
                        "--no-sources",
                        "--no-cache-dir",
                        "-e",
                        ".",
                        "numpy==2.0.2",
                        "scipy==1.15.3",
                        "pytest>=8,<10",
                    ],
                    ["python", "-m", "uv", "pip", "check", "--python", python],
                    [python, "runpod/bounded.py", "--output", str(report)],
                ]
                if profile == "synthesis":
                    commands[-1][1] = "runpod/synthesis_pair.py"
                elif profile == "paired":
                    commands[2][commands[2].index(".")] = ".[verify]"
                    if relay_role():
                        commands[2].append("pyrage==1.3.0")
                    commands[-1][1] = (
                        "runpod/precision_worker.py"
                        if env.get("SPT_PRECISION_PAIR") == "true"
                        else "runpod/paired_worker.py"
                    )
                    env["TF_ENABLE_ONEDNN_OPTS"] = "0"
                elif profile == "five-stem":
                    commands[2][commands[2].index(".")] = (
                        ".[verify]"
                        if os.environ.get("SPT_CLI_ACCEPTANCE") == "true"
                        else ".[convert]"
                    )
            elif profile != "four-stem":
                raise ValueError("Unknown benchmark profile")
            env.update(
                OPENBLAS_NUM_THREADS="2",
                OMP_NUM_THREADS="2",
                TF_NUM_INTRAOP_THREADS="2",
                TF_NUM_INTEROP_THREADS="2",
                TF_CPP_MIN_LOG_LEVEL="2",
            )
        elif task in {"global-export", "global-training-export"}:
            commands = [["python", "runpod/global_inputs.py", "--output", str(report)]]
            if task == "global-training-export":
                commands[0].append("--training")
        elif task != "smoke":
            raise ValueError("Unknown worker task")
        if task not in {"global-export", "global-training-export"}:
            # Bootstrap only; all dependency resolution/installation below uses uv.
            commands.insert(0, ["python", "-m", "pip", "install", "uv==0.13.4"])
        relay = relay_role()
        if relay and (
            len(commands) != len(BOOT) or (RESTORE_FILE.parent / "precision.stage").exists()
        ):
            raise RuntimeError("Invalid precision bootstrap state")
        if relay:
            # No dependencies required. Fail before spending time installing Torch.
            from precision_worker import environment

            boot = PREFLIGHT
            environment(env)
            boot = "starting"
        expiry = int(env["SPT_EXPIRY"])
        with log.open("w") as stream:
            for index, cmd in enumerate(commands):
                status = {
                    "status": "running",
                    "phase": f"{task}: command {index + 1}/{len(commands)}",
                }
                if relay:
                    boot = status["precision_boot"] = BOOT[index]
                RESULT = status
                process = subprocess.Popen(
                    cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True
                )
                try:
                    code = process.wait(timeout=max(1, expiry - time.time() - 180))
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise RuntimeError("Worker deadline exceeded") from None
                if code:
                    raise RuntimeError(f"Worker command failed with exit code {code}")
        result = {"status": "passed", "report": json.loads(report.read_text())}
    except Exception as error:  # noqa: BLE001 -- always publish a sanitized failure result
        result = {"status": "failed", "error": type(error).__name__}
        if boot == PREFLIGHT:
            code = error.args[0] if error.args else None
            result["precision_signal"] = (
                "env-timeout" if isinstance(error, TimeoutError) else failure(code)
            )
        elif report.exists():
            result["report"] = json.loads(report.read_text())
    if env.get("SPT_RELAY_COMMITMENT"):
        result["precision_boot"] = boot
        if result["status"] == "failed" and boot in BOOT[:-1]:
            result["precision_signal"] = classify(log)
    if env.get("SPT_BENCHMARK_PROFILE") not in {"paired", "synthesis"}:
        result["log_tail"] = log.read_text(errors="replace")[-100_000:] if log.exists() else ""
    RESULT = result


if __name__ == "__main__":
    if len(TOKEN) < 32:
        raise SystemExit("Missing result token")
    server = ThreadingHTTPServer(("0.0.0.0", 8888), Handler)
    threading.Thread(target=run, daemon=True).start()
    server.serve_forever()
