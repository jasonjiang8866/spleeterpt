"""Verify downloaded evidence in a fresh process after compute deletion; no API."""

import argparse
import hashlib
import json
import os
import tarfile
from functools import partial
from pathlib import Path

from bass_window_result import audit as audit_bass_window
from bounded_result import validate
from finetune_result import validate_export
from gpu_profile import ADA, ADA_BLOCK6_RATE_CAP, MIG24, validate_runtime


def verify(root, *, allow_rejected=False):
    meta = json.loads((root / "provision.json").read_text())
    if meta.get("cleanup_confirmed") is not True or meta.get("benchmark_profile") != "five-stem":
        raise ValueError("Compute deletion is not confirmed for five-stem run")
    result = json.loads((root / "result.json").read_text())
    report = result["report"]
    if (
        report.get("commit") != meta["commit"]
        or report.get("pod_id") != meta["pod_id"]
        or report.get("global_volume_id") != meta["global_volume_id"]
        or report.get("kind") != "five-stem-bounded-v1"
    ):
        raise ValueError("Recovered experiment identity mismatch")
    validate_runtime(report["gpu_runtime"], meta["gpu_id"])
    validate_export(root / "listening-and-metrics.tar", report)
    cli_profile = meta.get("cuda_cli_profile", "default")
    if cli_profile not in ("default", "fft64") or (
        cli_profile == "fft64" and meta.get("cli_acceptance") is not True
    ):
        raise ValueError("Unexpected CUDA CLI precision profile in provisioning")
    if "cuda_cli" in report or "cuda-cli.json" in report["bundle"]["files"]:
        with tarfile.open(root / "listening-and-metrics.tar", "r:") as archive:
            cli = json.load(archive.extractfile("cuda-cli.json"))
        if cli.get("cli_profile", "default") != cli_profile or cli != report.get("cuda_cli"):
            raise ValueError("Archived CUDA CLI evidence differs from selected profile or report")
    accepted = True
    try:
        validate(
            result,
            meta["commit"],
            meta["global_volume_id"],
            meta["pod_id"],
            report["experiment"],
            five_stem=True,
            expected_gpu=meta["gpu_id"],
            expected_fft_policy=meta.get("fft_batch_policy", "native"),
            cli_acceptance=meta.get("cli_acceptance", False),
            expected_cli_profile=cli_profile,
        )
    except ValueError:
        if not allow_rejected:
            raise
        accepted = False
    recovered = {
        "cuda_cli_profile": cli_profile,
        "source_commit": meta["commit"],
        "fft_batch_policy": meta.get("fft_batch_policy", "native"),
        "release_eligible": False,
        "compute_deleted": True,
        "bundle_sha256": report["bundle"]["sha256"],
        "recovery": "fresh process after verified Pod disappearance",
        "execution_location": "GitHub Actions"
        if os.environ.get("GITHUB_ACTIONS") == "true"
        else "local",
        "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "all_members_verified": True,
        "gpu_acceptance_revalidated": accepted,
        "acceptance_status": "accepted" if accepted else "rejected",
    }
    if cli_profile == "fft64":
        from precision_result import compare_cli_to_screen

        recovered["cuda_cli_screen_replay"] = (
            compare_cli_to_screen(report["cuda_cli"], meta["commit"])
            if "cuda_cli" in report
            else {"status": "missing_cli_report"}
        )
    if meta.get("cuda_bass_study"):
        if cli_profile != "fft64":
            raise ValueError("Bass window requires the FFT64 CLI baseline")
        recovered["cuda_bass_status"] = "missing"
        if "bass-window.json" in report["bundle"]["files"]:
            with tarfile.open(root / "listening-and-metrics.tar", "r:") as archive:
                study = json.load(archive.extractfile("bass-window.json"))
            cli = report["cuda_cli"]
            case = cli["calibration"]["music_multiwindow"]
            if (
                study["source_commit"] != meta["commit"]
                or study["device"] != "cuda"
                or study["release_eligible"] is not False
                or study["matches_historical_cuda_baseline"] is not True
                or study["checkpoint_sha256"] != cli["checkpoint_sha256"]
                or study["input_pcm_sha256"] != case["input_pcm_sha256"]
                or study["reference_sha256"] != case["reference_sha256"]
                or study["native_full_sha256"] != case["output_pcm_sha256"]["full"]
            ):
                raise ValueError("Recovered bass window evidence differs from CUDA CLI or controls")
            recovered["cuda_bass_audit"] = audit_bass_window(study)
            recovered["cuda_bass_status"] = "complete"
        elif report["complete"]:
            raise ValueError("Completed worker omitted the requested bass window study")
    frame_scope = meta.get("cuda_drum_frame_scope", False)
    if frame_scope and not meta.get("cuda_drum_logits"):
        raise ValueError("Four-frame study requires the drum-logit profile")
    native_tail = meta.get("cuda_native_drum_tail", False)
    block6 = meta.get("cuda_drum_block6", False)
    block6_4090 = meta.get("cuda_drum_block6_4090", False)
    if block6_4090 and (
        block6_4090 is not True
        or block6 is not True
        or meta.get("gpu_rate_cap_usd_per_hour") != ADA_BLOCK6_RATE_CAP
        or not 0 < meta.get("cost_per_hour", 0) <= ADA_BLOCK6_RATE_CAP
    ):
        raise ValueError("Invalid RTX 4090 block 6 profile or rate")
    if block6 and not native_tail:
        raise ValueError("Block 6 replay requires the native drum profile")
    if native_tail and meta.get("cuda_drum_logits"):
        raise ValueError("Select one drum study")
    if meta.get("cuda_drum_logits") or native_tail:
        from drum_logits_result import audit as audit_drum_logits

        if (
            meta["gpu_id"] != (ADA if block6_4090 else MIG24)
            or cli_profile != "fft64"
            or any(
                meta.get(k) for k in ("cuda_drum_scope", "cuda_bass_study", "cuda_early_decoder")
            )
        ):
            raise ValueError("Drum studies require standalone FFT64 acceptance on the selected GPU")
        audit_study = audit_drum_logits
        label, filename = "drum_logits", "drum-logits.json"
        if block6:
            from drum_block6_result import audit as audit_block6

            audit_study = partial(audit_block6, expected_gpu=meta["gpu_id"])
            label, filename = "drum_block6", "drum-block6.json"
        elif native_tail:
            from native_drum_tail_result import audit as audit_native

            audit_study = audit_native
            label, filename = "native_drum_tail", "native-drum-tail.json"
        elif frame_scope:
            from drum_frames_result import audit as audit_frames

            audit_study = audit_frames
            label, filename = "drum_frames", "drum-frames.json"
        recovered[f"{label}_status"] = "missing"
        if filename in report["bundle"]["files"]:
            with tarfile.open(root / "listening-and-metrics.tar", "r:") as archive:
                study = json.load(archive.extractfile(filename))
            recovered[f"{label}_summary"] = audit_study(study, report["cuda_cli"], meta["commit"])
            recovered[f"{label}_status"] = "complete"
        elif report["complete"]:
            raise ValueError(f"Completed worker omitted {filename}")
    drum_scope = meta.get("cuda_drum_scope", False)
    if drum_scope or meta.get("cuda_early_decoder"):
        from early_decoder_result import audit

        key = "drum_scope" if drum_scope else "early_decoder"
        name = "drum-scope.json" if drum_scope else "native-early-decoder.json"
        if drum_scope and (
            meta["gpu_id"] != MIG24 or meta.get("cuda_early_decoder") or meta.get("cuda_bass_study")
        ):
            raise ValueError("Drum scope requires a standalone Blackwell MIG experiment")
        if cli_profile != "fft64":
            raise ValueError("Native decoder screen requires FFT64")
        recovered[f"{key}_status"] = "missing"
        if name in report["bundle"]["files"]:
            with tarfile.open(root / "listening-and-metrics.tar", "r:") as archive:
                study = json.load(archive.extractfile(name))
            recovered[f"{key}_summary"] = audit(
                study,
                report["cuda_cli"],
                device="cuda",
                commit=meta["commit"],
                drum_scope=drum_scope,
            )
            recovered[f"{key}_status"] = "complete"
        elif report["complete"]:
            raise ValueError(f"Completed worker omitted native decoder screen: {name}")
    precision = meta.get("cuda_precision_study", False)
    if precision or meta.get("cuda_settings_study"):
        filename = "cuda-precision.json" if precision else "cuda-settings.json"
        status = "cuda_precision_status" if precision else "cuda_settings_status"
        recovered[status] = "missing"
        if filename in report["bundle"]["files"]:
            with tarfile.open(root / "listening-and-metrics.tar", "r:") as archive:
                study = json.load(archive.extractfile(filename))
            if study["source_commit"] != meta["commit"] or study["release_eligible"] is not False:
                raise ValueError("CUDA settings study identity mismatch")
            if study.get("study_kind", "backend") != ("precision" if precision else "backend"):
                raise ValueError("Unexpected CUDA study kind")
            recovered[status] = "partial"
            if study["complete"]:
                cli = report["cuda_cli"]
                original = cli["calibration"]["music_original"]
                case = study["cases"]["music_original"]
                if (
                    study["checkpoint_sha256"] != cli["checkpoint_sha256"]
                    or case["input_pcm_sha256"] != original["input_pcm_sha256"]
                    or case["reference_sha256"] != original["reference_sha256"]
                ):
                    raise ValueError("CUDA settings study calibration mismatch")
                if precision:
                    from precision_result import audit

                    recovered["cuda_precision_audit"] = audit(study)
                recovered[status] = "complete"
    (root / "recovery.json").write_text(json.dumps(recovered, indent=2) + "\n")
    print(f"PASS: archive recovery after compute deletion; GPU acceptance={accepted}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runpod-results"))
    parser.add_argument(
        "--allow-rejected",
        action="store_true",
        help="Recover rejected evidence without marking GPU acceptance passed",
    )
    args = parser.parse_args()
    verify(args.directory, allow_rejected=args.allow_rejected)
