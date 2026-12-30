"""Offline acceptance, failure and cleanup tests for the fixed-spectrum profile."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import benchmark_control as controller
import synthesis_pair as pair
from gpu_profile import ADA, MIG24
from test_benchmark_control import ENV, Fake

SETTINGS = dict(
    ENV,
    GITHUB_EVENT_NAME="workflow_dispatch",
    SPT_BENCHMARK_PROFILE="synthesis",
    SPT_TARGETS="pair",
    SPT_EXPECTED_SHA=ENV["GITHUB_SHA"],
)


def fixture(gpu):
    base = pair.provenance(ENV["GITHUB_SHA"], "456-1", "abc", "global1")
    rt = {
        "requested_gpu": gpu,
        "name": gpu,
        "device_count": 1,
        "total_memory_bytes": 24 * 1024**3,
        "capability": [8, 9] if gpu == ADA else [12, 0],
    }
    empty = {"at_joins": 0, "elsewhere": 0}
    row = {
        "inverse_changes": 0,
        "inverse_by_block": [0] * 3,
        "windowed_by_block": [0] * 3,
        "tail": empty,
        "frames": empty,
        "refold": empty,
        "frames_vs_refold": empty,
        "tail_vs_refold": empty,
    }
    m = dict(
        deepcopy(pair.FIXTURE),
        device="cuda",
        torch="2.8.0+cu128",
        results={key: deepcopy(row) for key in ("fixed", "native", "pad_last")},
    )
    m.update({k: "f" * 64 for k in pair.HASHES})
    return dict(base, driver="580.00.01", runtime=rt, measurement=m)


class SynthesisTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.env = patch.dict(os.environ, SETTINGS | {"RUNNER_TEMP": tmp.name}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def launch(self, api, *, image=pair.IMAGE, report=None, **changes):
        target = "4090" if api.gpu == ADA else "blackwell"
        with (
            patch.dict(os.environ, {"SPT_PAIRED_TARGET": target, **changes}),
            patch.object(controller, "ensure_global", return_value={"id": "global1"}),
            patch.object(controller, "resolve_image", return_value=image),
            patch.object(controller, "mig_regions", return_value=["US-PA-1"]),
            patch.object(controller, "check", return_value={}),
            patch.object(
                controller,
                "request",
                return_value={"status": "passed", "report": report or fixture(api.gpu)},
            ),
            redirect_stdout(io.StringIO()),
        ):
            controller.launch(api)

    def test_only_explicit_fresh_dispatch(self):
        for change in (
            {"GITHUB_REF": "refs/heads/pr"},
            {"GITHUB_EVENT_NAME": "push"},
            {"GITHUB_RUN_ATTEMPT": "2"},
            {"SPT_EXPECTED_SHA": "b" * 40},
            {"SPT_CONFIRM_BENCHMARK": "false"},
            {"SPT_TARGETS": "4090"},
            {"SPT_PAIRED_TARGET": "other"},
            {"SPT_PRECISION_PAIR": "true"},
            {"SPT_RELAY_COMMITMENT": "ab"},
            {"SPT_ALLOW_4090_FALLBACK": "true"},
            {"SPT_FFT_BATCH_STUDY": "true"},
            {"SPT_CUDA_CLI_PROFILE": "fft64"},
            {"image": "moved"},
        ):
            api = Fake(gpu=ADA)
            with self.subTest(change=change), self.assertRaises((ValueError, RuntimeError)):
                self.launch(api, **change)
            self.assertFalse(api.calls)

    def test_validate_counts_identity_and_privacy(self):
        for patch_path, bad in (
            ("runtime.name", MIG24),
            ("driver", "extra data"),
            ("source_commit", "b" * 40),
            ("experiment", "456-2"),
            ("global_volume_id", "no"),
            ("pod_id", "no"),
            ("measurement.device", "cpu"),
            ("measurement.fixture", "gaussian"),
            ("measurement.input_sha256", "f" * 64),
            ("measurement.joins", []),
            ("measurement.results.fixed.raw", 1),
            ("measurement.results.fixed.frames", {"at_joins": 0, "elsewhere": True}),
            ("measurement.results.native.inverse_by_block", [0, 0, 1]),
            ("measurement.results.native.windowed_by_block", [0, 1, 0]),
            ("measurement.results.native.frames", {"at_joins": 12, "elsewhere": 0}),
            ("measurement.results.native.tail", {"at_joins": 61441, "elsewhere": 0}),
            ("measurement.results.pad_last.inverse_changes", True),
            ("release_eligible", True),
            ("holdout_opened", True),
            ("script_sha256", "a" * 64),
        ):
            report = fixture(ADA)
            obj = report
            *steps, field = patch_path.split(".")
            for step in steps:
                obj = obj[step]
            obj[field] = bad
            with self.subTest(field=patch_path), self.assertRaises(ValueError):
                pair.validate(
                    report,
                    {
                        "commit": ENV["GITHUB_SHA"],
                        "pod_id": "abc",
                        "global_volume_id": "global1",
                        "gpu_id": ADA,
                    },
                    "456-1",
                )

    def test_nonzero_observation_is_valid(self):
        report = fixture(ADA)
        row = report["measurement"]["results"]["native"]
        row.update(inverse_changes=2, inverse_by_block=[0, 0, 2], windowed_by_block=[0, 0, 2])
        for name in ("frames", "tail", "refold"):
            row[name] = {"at_joins": 0, "elsewhere": 2}
        self.launch(Fake(gpu=ADA), report=report)

    def test_reject_missing_receipt_and_cleanup_failure(self):
        mig = Fake()
        with self.assertRaises(FileNotFoundError):
            self.launch(mig)
        self.launch(Fake(gpu=ADA))
        path = pair.folder("4090") / "provision.json"
        data = json.loads(path.read_bytes())
        for key in (
            "cleanup_confirmed",
            "measurement_verified",
            "image",
            "commit",
            "global_volume_id",
        ):
            path.write_text(json.dumps(data | {key: False}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.launch(mig)
        self.assertEqual(mig.calls, [])

    def test_failures_still_delete_once(self):
        for fault in ("lost", "rate", "bad measurement"):
            api = Fake(gpu=ADA, lost=fault == "lost", rate=0.91 if fault == "rate" else 0.9)
            report = fixture(ADA)
            report["runtime"]["name"] = "bad GPU"
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(os.environ, {"RUNNER_TEMP": tmp}),
                self.subTest(fault=fault),
                self.assertRaises((RuntimeError, ValueError)),
            ):
                self.launch(api, report=report)
            calls = [c[1] for c in api.calls]
            self.assertEqual(calls.count("DELETE"), 1)
            self.assertEqual(calls.count("POST"), 1)
            self.assertFalse(api.items)

    def test_pair_limits_and_summary(self):
        for gpu, rate in [(ADA, 0.90), (MIG24, 0.69)]:
            api = Fake(gpu=gpu, rate=rate)
            self.launch(api)
            self.assertFalse(api.items)
            self.assertEqual([c[1] for c in api.calls], ["POST", "GET", "DELETE"])
            payload = api.calls[0][2]
            self.assertEqual(payload["gpu"]["id"], gpu)
            self.assertEqual(payload["gpu"]["minCudaVersion"], "12.8")
            self.assertEqual(payload["image"], pair.IMAGE)
            self.assertNotIn("RUNPOD_API_KEY", payload["env"])
            self.assertIn("unset RUNPOD_API_KEY", payload["cmd"][0])
        pair.summarize()
        text = (self.path / "synthesis-summary.json").read_text()
        self.assertNotIn("global1", text)
        self.assertNotIn("pod_id", text)
        self.assertNotIn("global_volume_id", text)
        self.assertNotIn("token", text)
        result = json.loads(text)
        self.assertEqual(result["lease_seconds"], 1200)
        self.assertEqual(set(result["devices"]), {"4090", "blackwell"})
        self.assertTrue(all(d["cleanup_confirmed"] for d in result["devices"].values()))
