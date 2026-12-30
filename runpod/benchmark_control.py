"""One bounded GPU launch, account key stays on Actions, compute-only cleanup."""

import json
import math
import os
import re
import secrets
import signal
import sys
import time
from pathlib import Path

from benchmark_budget import LEASE_SECONDS, RATE_CAP, check
from control import Runpod, cleanup, identity, owned, request, resolve_image
from global_storage import NAME, NoGpuCapacity, ensure_global, mig_regions
from gpu_profile import ADA, ADA_BLOCK6_RATE_CAP, MIG24
from quality import ROOT

sys.path.insert(0, str(ROOT / "scripts"))


class BenchmarkDeadline(Exception):
    """Must not be swallowed by retryable transport-error handling."""


def select_gpu(api, profile, *, block6_4090=False):
    """Pin the dedicated replay to Ada. Other profiles retain MIG-first placement."""
    if block6_4090:
        return ADA, ADA_BLOCK6_RATE_CAP, mig_regions(api, ADA, rate_cap=ADA_BLOCK6_RATE_CAP)
    try:
        return MIG24, RATE_CAP, mig_regions(api, MIG24)
    except NoGpuCapacity:
        if profile != "five-stem" or os.environ.get("SPT_ALLOW_4090_FALLBACK") != "true":
            raise
        return ADA, 1.0, mig_regions(api, ADA, rate_cap=1.0)


def launch(api):
    repo, repo_id = identity()
    profile = os.environ.get("SPT_BENCHMARK_PROFILE", "four-stem")
    if profile not in (
        "four-stem",
        "vocal",
        "convergence",
        "bounded",
        "five-stem",
        "paired",
        "synthesis",
    ):
        raise RuntimeError("Unknown benchmark profile; refusing compute")
    fft_policy = (
        "pad-long-tail"
        if profile == "five-stem" and os.environ.get("SPT_FFT_BATCH_STUDY") == "true"
        else "native"
    )
    cli_acceptance = os.environ.get("SPT_CLI_ACCEPTANCE") == "true"
    settings_study = os.environ.get("SPT_CUDA_SETTINGS_STUDY") == "true"
    precision_study = os.environ.get("SPT_CUDA_PRECISION_STUDY") == "true"
    cli_profile = os.environ.get("SPT_CUDA_CLI_PROFILE", "default")
    bass_study = os.environ.get("SPT_CUDA_BASS_STUDY") == "true"
    early_decoder = os.environ.get("SPT_CUDA_EARLY_DECODER") == "true"
    drum_scope = os.environ.get("SPT_CUDA_DRUM_SCOPE") == "true"
    frame_scope = cli_profile == "fft64-drum-frames"
    drum_logits = frame_scope or cli_profile == "fft64-drum-logits"
    block6_4090 = cli_profile == "fft64-drum-block6-4090"
    block6 = block6_4090 or cli_profile == "fft64-drum-block6"
    native_tail = block6 or cli_profile == "fft64-drum-tail"
    if drum_logits or native_tail:
        cli_profile = "fft64"
    if (drum_scope or drum_logits or native_tail) and os.environ.get(
        "SPT_ALLOW_4090_FALLBACK"
    ) == "true":
        raise ValueError("Drum studies require a fixed GPU selection with fallback disabled")
    experiments = (early_decoder, bass_study, drum_scope, drum_logits, native_tail)
    if sum(experiments) > 1:
        raise ValueError("Select one decoder experiment per run")
    if any(experiments) and (profile != "five-stem" or cli_profile != "fft64"):
        raise ValueError("Decoder study requires five-stem FFT64 CLI acceptance")
    if cli_profile not in ("default", "fft64"):
        raise ValueError("Unknown CUDA CLI profile")
    if cli_profile == "fft64" and (not cli_acceptance or settings_study or precision_study):
        raise ValueError("FFT64 requires standalone CLI acceptance")
    if settings_study and precision_study:
        raise ValueError("Select one CUDA study per run")
    if (settings_study or precision_study) and not cli_acceptance:
        raise ValueError("CUDA settings study requires CLI acceptance")
    if cli_acceptance and fft_policy != "pad-long-tail":
        raise ValueError("CLI acceptance requires the five-stem FFT study")
    sha = os.environ["GITHUB_SHA"]
    run, attempt = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    if (
        os.environ["GITHUB_REF"] != "refs/heads/main"
        or not re.fullmatch(r"[a-f0-9]{40}", sha)
        or not run.isdigit()
        or not attempt.isdigit()
    ):
        raise RuntimeError("Benchmark requires exact main commit and Actions identity")
    if os.environ.get("SPT_CONFIRM_BENCHMARK") != "true":
        raise RuntimeError("Explicit paid benchmark dispatch required")
    paired = profile == "paired"
    synthesis = profile == "synthesis"
    precision_flag = os.environ.get("SPT_PRECISION_PAIR", "false")
    precision_pair = precision_flag == "true"
    if precision_flag not in ("true", "false"):
        raise ValueError("Unknown precision replay selection")
    relay = bool(os.getenv("SPT_RELAY_COMMITMENT"))
    if relay and not precision_pair:
        raise ValueError("Global relay requires the private precision pair")
    if precision_pair and (
        not paired
        or attempt != "1"
        or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or os.environ.get("SPT_ALLOW_4090_FALLBACK", "false") != "false"
        or os.environ.get("SPT_FFT_BATCH_STUDY", "false") != "false"
    ):
        raise ValueError("Precision replay requires a first-attempt manual paired target")
    if synthesis:
        import synthesis_pair

        if cli_acceptance or cli_profile != "default" or any(experiments):
            raise ValueError("Do not mix synthesis with model studies")
        target = synthesis_pair.target_from_env()
    if paired:
        if cli_acceptance or cli_profile != "default" or any(experiments):
            raise ValueError("Do not mix paired replay with other studies")
        if precision_pair:
            from precision_transfer import prepare
        else:
            from paired_control import prepare

        target, reference = prepare()
        cli_profile = "fft64"
    if any(owned(p, repo, repo_id) for p in api.pods()):
        raise RuntimeError("A managed Pod already exists; refusing another paid launch")
    global_volume = ensure_global(api, create=False)
    if synthesis and target == "4090":
        if any(synthesis_pair.folder(k).exists() for k in synthesis_pair.GPUS):
            raise RuntimeError("Synthesis attempt already started")
        target, regions = synthesis_pair.choose_first(api, mig_regions)
        gpu_id, rate_cap = synthesis_pair.GPUS[target], synthesis_pair.CAPS[target]
    else:
        gpu_id, rate_cap, regions = select_gpu(
            api, profile, block6_4090=block6_4090 or (paired and target == "4090")
        )
    budget = check(api)
    budget["gpu_rate_cap_usd_per_hour"] = rate_cap
    image = resolve_image()
    output = Path("runpod-results")
    experiment = run + "-" + attempt
    if synthesis:
        if image != synthesis_pair.IMAGE:
            raise RuntimeError("Unexpected CUDA image digest")
        output = synthesis_pair.folder(target)
        budget["lease_seconds"] = synthesis_pair.LEASES[target]
        if target == "blackwell":
            synthesis_pair.receipt(
                synthesis_pair.first_target(), sha, experiment, global_volume["id"]
            )
    if paired:
        output = reference.parent / ("paired-" + target)
        if target == "blackwell" and os.environ.get("SPT_PAIR_BOTH") == "true":
            first = json.loads((output.parent / "paired-4090/provision.json").read_text())
            if (
                first["cleanup_confirmed"] is not True
                or first["image"] != image
                or first["commit"] != sha
                or first["gpu_id"] != ADA
                or first["global_volume_id"] != global_volume["id"]
                or (precision_pair and first.get("measurement_verified") is not True)
            ):
                raise RuntimeError("First device not cleaned up or inputs changed")
    if relay:
        import precision_relay
        import precision_status

        relay_env, relay_meta = precision_relay.provision(target, reference, experiment)
    output.mkdir(mode=0o700, exist_ok=not (paired or synthesis))
    token = secrets.token_urlsafe(32)
    print("::add-mask::" + token, flush=True)
    started = time.time()
    lease = synthesis_pair.LEASES[target] if synthesis else LEASE_SECONDS
    expiry = int(started) + lease
    name = f"spt-{repo_id}-{run}-{attempt}-{expiry}"
    meta = {
        "commit": sha,
        "image": image,
        "pod_name": name,
        "expires_at": expiry,
        "global_volume_id": global_volume["id"],
        "budget": budget,
        "task": "benchmark",
        "benchmark_profile": profile,
        "fft_batch_policy": fft_policy,
        "cli_acceptance": cli_acceptance,
        "cuda_cli_profile": cli_profile,
        "cuda_bass_study": bass_study,
        "cuda_early_decoder": early_decoder,
        "cuda_drum_scope": drum_scope,
        "cuda_drum_block6": block6,
        "cuda_drum_block6_4090": block6_4090,
        "cuda_native_drum_tail": native_tail,
        "cuda_drum_logits": drum_logits,
        "cuda_drum_frame_scope": frame_scope,
        "cuda_settings_study": settings_study,
        "cuda_precision_study": precision_study,
        "gpu_id": gpu_id,
        "gpu_rate_cap_usd_per_hour": rate_cap,
    }

    def save():
        (output / "provision.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")

    if relay:
        meta.update(relay_meta)
    if paired:
        from paired_pcm import PIN

        meta["frozen_sha256"] = PIN
        if precision_pair:
            meta["precision_pair"] = True
        else:
            meta["recipient"] = os.environ["SPT_RECIPIENT"]
    save()
    payload = {
        "name": name,
        "image": image,
        "cloud": "SECURE",
        "gpu": {
            "id": gpu_id,
            "count": 1,
            "minRamPerGpu": 16,
            "minVcpuCountPerGpu": 4,
            "minCudaVersion": "12.8",
        },
        "disk": 80 if profile == "convergence" else 40,
        "mounts": {"global": [{"volumeId": global_volume["id"], "path": "/global"}]},
        "dataCenterIds": regions,
        "ports": ["8888/http"],
        "entrypoint": ["/bin/bash", "-lc"],
        "cmd": [
            "set -eu; "
            # RunPod adds a Pod-scoped key independently of the controller payload.
            + ("unset RUNPOD_API_KEY; " if precision_pair or synthesis else "")
            + "mkdir -p /workspace; cd /workspace; git clone https://github.com/"
            + repo
            + ".git source; cd source; git checkout --detach "
            + sha
            + "; exec python -u runpod/worker.py"
        ],
        "env": {
            "SPT_MANAGED_BY": repo,
            "SPT_RESULT_TOKEN": token,
            "SPT_COMMIT": sha,
            "SPT_EXPIRY": str(expiry),
            "SPT_TASK": "benchmark",
            "SPT_BENCHMARK_PROFILE": profile,
            "SPT_FFT_BATCH_POLICY": fft_policy,
            "SPT_CUDA_CLI_PROFILE": cli_profile,
            "SPT_CUDA_BASS_STUDY": str(bass_study).lower(),
            "SPT_CUDA_DRUM_SCOPE": str(drum_scope).lower(),
            "SPT_CUDA_DRUM_BLOCK6": str(block6).lower(),
            "SPT_CUDA_NATIVE_DRUM_TAIL": str(native_tail).lower(),
            "SPT_CUDA_DRUM_LOGITS": str(drum_logits).lower(),
            "SPT_CUDA_DRUM_FRAME_SCOPE": str(frame_scope).lower(),
            "SPT_CUDA_EARLY_DECODER": str(early_decoder).lower(),
            "SPT_CLI_ACCEPTANCE": str(cli_acceptance).lower(),
            "SPT_CUDA_PRECISION_STUDY": str(precision_study).lower(),
            "SPT_CUDA_SETTINGS_STUDY": str(settings_study).lower(),
            "SPT_GPU_ID": gpu_id,
            "PYTHONUNBUFFERED": "1",
            "SPT_GLOBAL_VOLUME_ID": global_volume["id"],
            "SPT_GLOBAL_VOLUME_NAME": NAME,
            "SPT_VOLUME_ID": global_volume["id"],
            "SPT_EXPERIMENT": experiment,
        },
    }

    if precision_pair:
        payload["env"]["SPT_PRECISION_PAIR"] = "true"
    if relay:
        payload["env"].update(relay_env)
    if profile == "convergence":
        payload["env"]["SPT_SNAPSHOT_SHA256"] = (
            "172c50e5310b22ceab3d4813a4ba1146c682db682c8aebc4c03ad235de376964"
        )

    def deadline(*_):
        raise BenchmarkDeadline("Benchmark deadline/cancellation; releasing compute")

    previous = {
        s: signal.signal(s, deadline) for s in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT)
    }
    signal.alarm(max(1, expiry - int(time.time()) - 60))
    rate = None
    try:
        # Exactly one POST. A lost response still enters name-based cleanup.
        pod = api.call("/pods", "POST", payload)
        pod_id = pod["id"]
        if not re.fullmatch(r"[a-zA-Z0-9]+", pod_id):
            raise RuntimeError("Invalid Pod identity")
        meta["pod_id"] = pod_id
        save()
        detail = api.call("/pods/" + pod_id)
        value = detail.get("cost")
        rate = float(value) if not isinstance(value, bool) else math.nan
        if (
            not math.isfinite(rate)
            or not 0 < rate <= rate_cap
            or detail.get("gpu", {}).get("id") != gpu_id
        ):
            rate = None
            raise RuntimeError("Actual GPU identity/rate not approved; releasing immediately")
        meta["cost_per_hour"] = rate
        save()
        label = "synthesis worker" if synthesis else pod_id
        print(f"Created {label}: ${rate}/hour, {gpu_id}, {lease // 60}-minute lease", flush=True)
        url = f"https://{pod_id}-8888.proxy.runpod.net/result"
        last = None
        last_phase = None
        delivered = False
        relay_probe = False
        while time.time() < expiry - 120:
            if relay and not delivered and time.time() > started + 600:
                raise BenchmarkDeadline("No verified relay transfer within ten minutes")
            try:
                result = request(url, token=token)
            except RuntimeError:
                time.sleep(15)
                continue
            if relay:
                phase = precision_status.stage(result.get("precision_stage"))
                if phase != last_phase:
                    last_phase = meta["last_precision_stage"] = phase
                    print("Precision stage:", phase, flush=True)
                    save()
                if result.get("status") == "failed":
                    signal_name = precision_status.failure(result.get("precision_signal"))
                    meta.update(relay_failed_at=phase, relay_failure_signal=signal_name)
                    print(f"Precision worker failed at {phase} (signal {signal_name})", flush=True)
                    raise RuntimeError("Precision worker stopped")
                if result.get("status") not in {"running", "passed"}:
                    raise RuntimeError("Unexpected precision worker state")
            if relay and not delivered:
                uploaded = target == "4090" and result.get("precision_uploaded") is True
                if not uploaded:
                    if result.get("status") != "running":
                        raise RuntimeError("Worker stopped before a verified transfer")
                    if phase != precision_status.READY:
                        time.sleep(5)
                        continue
                if not relay_probe:
                    from transfer import probe_transfer

                    probe_transfer(url.removesuffix("result") + "checkpoint", token)
                    relay_probe = True
                    if target == "4090" and not uploaded:
                        print("Ready for the private calibration upload", flush=True)
                if target == "4090" and not uploaded:
                    time.sleep(5)
                    continue
                if target == "blackwell":
                    precision_relay.send_identity(
                        url.removesuffix("result") + "restore",
                        token,
                        reference,
                        relay_env["SPT_RELAY_IDENTITY_SHA256"],
                    )
                delivered = meta["relay_transfer_confirmed"] = True
                save()
                print("Relay transfer confirmed", flush=True)
            elif paired and not delivered and result.get("status") == "running":
                from transfer import probe_transfer

                probe_transfer(url.removesuffix("result") + "checkpoint", token)
                if precision_pair:
                    from precision_transfer import upload
                else:
                    from transfer import upload_reference as upload

                upload(url.removesuffix("result") + "restore", token, reference)
                delivered = meta["reference_delivered"] = True
                save()
                print("Verified frozen PCM delivery", PIN, flush=True)
            if result.get("status") in {"passed", "failed"}:
                if synthesis:
                    if result["status"] != "passed":
                        raise RuntimeError("Synthesis worker failed")
                    synthesis_pair.validate(result["report"], meta, experiment)
                    (output / "measurement.json").write_text(
                        json.dumps(result["report"], allow_nan=False)
                    )
                    meta["measurement_verified"] = True
                    save()
                    return
                if paired:
                    if not delivered:
                        raise RuntimeError("Worker stopped before reference delivery")
                    if precision_pair:
                        from precision_transfer import retrieve

                        retrieve(result, output, meta, experiment)
                        if relay:
                            precision_relay.receipt(target, result, relay_env, meta)
                        meta["measurement_verified"] = True
                    else:
                        from paired_control import retrieve

                        retrieve(
                            url.removesuffix("result") + "checkpoint",
                            token,
                            result,
                            output,
                            meta,
                            experiment,
                            expiry,
                        )
                        meta["private_export_verified"] = True
                    save()
                    return
                (output / "result.json").write_text(
                    json.dumps(result, indent=2, allow_nan=False) + "\n"
                )
                from finetune_result import download_export

                # Preserve a completed bounded export even if post-run acceptance failed.
                # The retained report and archive still require independent acceptance.
                if isinstance(result.get("report", {}).get("bundle"), dict):
                    download_export(
                        url.removesuffix("result") + "checkpoint",
                        token,
                        result["report"],
                        output / "listening-and-metrics.tar",
                    )
                if profile in {"bounded", "five-stem"}:
                    from bounded_result import validate as validate_bounded

                    validate_bounded(
                        result,
                        sha,
                        global_volume["id"],
                        pod_id,
                        experiment,
                        five_stem=profile == "five-stem",
                        expected_gpu=gpu_id,
                        expected_fft_policy=fft_policy,
                        cli_acceptance=cli_acceptance,
                        expected_cli_profile=cli_profile,
                    )
                elif profile == "convergence":
                    from convergence_result import validate as validate_convergence

                    validate_convergence(result, sha, global_volume["id"], pod_id, experiment)
                else:
                    from benchmark_result import validate

                    validate(
                        result,
                        sha,
                        global_volume["id"],
                        pod_id,
                        experiment,
                        vocal=profile == "vocal",
                    )
                if profile not in {"convergence", "bounded", "five-stem"}:
                    from benchmark_metrics import timing_summary

                    meta["timing_summary"] = timing_summary(result["report"]["measurements"], rate)
                save()
                print("PASS: independent benchmark validation and export checks", flush=True)
                return
            from worker import PROGRESS

            phase = result.get("phase")
            if (
                not relay
                and isinstance(phase, str)
                and phase != last_phase
                and re.fullmatch(r"benchmark: command \d+/\d+", phase)
            ):
                print("Worker: " + phase, flush=True)
                last_phase = phase
            progress = result.get("progress")
            if isinstance(progress, str) and progress != last and PROGRESS.fullmatch(progress):
                print(progress, flush=True)
                last = progress
            time.sleep(15)
        raise RuntimeError("Benchmark polling deadline reached")
    finally:
        signal.alarm(0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        try:
            cleanup(api)
            # A successful DELETE is insufficient evidence of disappearance.
            remaining = [p for p in api.pods() if p.get("name") == name]
            if remaining:
                raise RuntimeError("Compute deletion not yet confirmed; inspect RunPod")
            meta["cleanup_confirmed"] = True
        finally:
            meta["controller_elapsed_seconds"] = time.time() - started
            meta["compute_cost_upper_estimate_usd"] = (
                rate * meta["controller_elapsed_seconds"] / 3600 if rate else None
            )
            meta["cost_scope"] = (
                "wall-clock at quoted rate; excludes persistent storage/request charges; not invoice"
            )
            save()
            if synthesis and rate:
                print(
                    f"{target} compute estimate ${meta['compute_cost_upper_estimate_usd']:.5f}, "
                    f"deletion confirmed {meta.get('cleanup_confirmed') is True}",
                    flush=True,
                )


if __name__ == "__main__":
    try:
        launch(Runpod())
    except Exception as error:  # noqa: BLE001 -- provider text may contain private account fields
        print(
            f"ERROR: {type(error).__name__}; benchmark incomplete; inspect artifacts and cleanup",
            flush=True,
        )
        raise SystemExit(1) from None
