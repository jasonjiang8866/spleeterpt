"""Paired budget, transfer, provenance and cleanup. No live credentials or network."""

import hashlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import benchmark_control
import paired_control
import paired_pcm
from gpu_profile import ADA, MIG24
from test_benchmark_control import ENV, Fake


class PairTests(unittest.TestCase):
    def test_wrong_bytes_or_length_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "bad.pcm"
            ref.write_bytes(b"")
            with self.assertRaises(ValueError):
                paired_pcm.verify_reference(ref)
            with ref.open("wb") as stream:
                stream.truncate(paired_pcm.SIZE)
            with self.assertRaisesRegex(ValueError, "Wrong frozen PCM"):
                paired_pcm.verify_reference(ref)

    def _launch_until_delivery(self, api, root, target, *, both):
        # The workflow also runs this suite with the operator's pair inputs in os.environ.
        env = {
            **ENV,
            "SPT_BENCHMARK_PROFILE": "paired",
            "SPT_PAIR_BOTH": "true" if both else "false",
            "SPT_RECIPIENT": "public",
        }
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(paired_control, "prepare", return_value=(target, root / "frozen.pcm")),
            patch.object(benchmark_control, "ensure_global", return_value={"id": "volume"}),
            patch.object(benchmark_control, "check", return_value={}),
            patch.object(benchmark_control, "mig_regions", return_value=["US-PA-1"]),
            patch.object(benchmark_control, "resolve_image", return_value="img"),
            patch.object(benchmark_control, "request", return_value={"status": "running"}),
            patch("transfer.probe_transfer"),
            patch("transfer.upload_reference", side_effect=RuntimeError("transfer failed")),
            redirect_stdout(io.StringIO()),
        ):
            benchmark_control.launch(api)

    @patch.dict(os.environ, {"SPT_PAIR_BOTH": "true"})
    def test_fixed_device_no_fallback_and_cleanup_on_failed_delivery(self):
        for target, gpu, cap in [("4090", ADA, 0.9), ("blackwell", MIG24, 0.69)]:
            api = Fake(gpu=gpu, rate=cap)
            with (
                self.subTest(target=target),
                tempfile.TemporaryDirectory() as tmp,
                self.assertRaisesRegex(RuntimeError, "transfer failed"),
            ):
                self._launch_until_delivery(api, Path(tmp), target, both=False)
            self.assertEqual(os.environ["SPT_PAIR_BOTH"], "true")
            self.assertEqual([c[1] for c in api.calls], ["POST", "GET", "DELETE"])
            self.assertEqual(api.calls[0][2]["gpu"]["id"], gpu)
            self.assertEqual(api.calls[0][2]["gpu"]["minCudaVersion"], "12.8")
            self.assertNotIn("RUNPOD_API_KEY", api.calls[0][2]["env"])
            self.assertEqual(api.items, [])

    def test_blackwell_in_pair_requires_matching_4090_cleanup_before_create(self):
        first = {
            "cleanup_confirmed": True,
            "image": "img",
            "commit": ENV["GITHUB_SHA"],
            "gpu_id": ADA,
            "global_volume_id": "volume",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt = root / "paired-4090/provision.json"
            receipt.parent.mkdir()
            for change in (
                None,
                {"cleanup_confirmed": False},
                {"image": "different"},
                {"commit": "b" * 40},
                {"gpu_id": MIG24},
                {"global_volume_id": "other"},
            ):
                api = Fake()
                with self.subTest(change=change):
                    if change is not None:
                        receipt.write_text(json.dumps(first | change))
                    error = FileNotFoundError if change is None else RuntimeError
                    with self.assertRaises(error):
                        self._launch_until_delivery(api, root, "blackwell", both=True)
                    self.assertEqual(api.calls, [])

            receipt.write_text(json.dumps(first))
            api = Fake()
            with self.assertRaisesRegex(RuntimeError, "transfer failed"):
                self._launch_until_delivery(api, root, "blackwell", both=True)
            self.assertEqual([c[1] for c in api.calls], ["POST", "GET", "DELETE"])
            self.assertEqual(api.items, [])

    def test_reject_reruns_unconfirmed_and_mixed_profiles_before_create(self):
        for changes in [
            {"GITHUB_RUN_ATTEMPT": "2"},
            {"GITHUB_EVENT_NAME": "pull_request"},
            {"SPT_ALLOW_4090_FALLBACK": "true"},
            {"SPT_PAIRED_TARGET": "unknown"},
            {"SPT_CONFIRM_BENCHMARK": "false"},
            {"SPT_CUDA_CLI_PROFILE": "fft64"},
        ]:
            api = Fake()
            with (
                patch.dict(
                    os.environ,
                    {
                        **ENV,
                        "SPT_BENCHMARK_PROFILE": "paired",
                        "SPT_PAIRED_TARGET": "4090",
                        "GITHUB_EVENT_NAME": "workflow_dispatch",
                        **changes,
                    },
                    clear=True,
                ),
                self.assertRaises((RuntimeError, ValueError)),
            ):
                benchmark_control.launch(api)
            self.assertFalse(api.calls)

    @unittest.skipUnless(importlib.util.find_spec("pyrage"), "requires the transfer environment")
    def test_age_receiver_authenticates_before_exposing_output(self):
        import pyrage

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dst, out, key = [root / name for name in ("src", "sealed", "out", "key")]
            src.write_bytes(b"a" * 1024)
            identity = pyrage.x25519.Identity.generate()
            with paired_pcm.private_file(key) as stream:
                stream.write(str(identity).encode())
            paired_pcm.seal(src, dst, [str(identity.to_public())])
            data = dst.read_bytes()
            self.assertNotIn(src.read_bytes(), data)
            with (
                patch.object(paired_pcm, "SIZE", 1024),
                patch.object(paired_pcm, "verify_reference"),
            ):
                dst.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                with self.assertRaises((pyrage.DecryptError, OSError, ValueError)):
                    paired_pcm.receive(dst, out, key)
                self.assertFalse(out.exists())
                dst.write_bytes(data)
                paired_pcm.receive(dst, out, key)
                self.assertEqual(out.read_bytes(), src.read_bytes())
                self.assertEqual(out.stat().st_mode & 0o777, 0o600)
                with self.assertRaises(FileExistsError):
                    paired_pcm.receive(dst, out, key)
            src.write_bytes(b'{"summary": {}}')
            paired_pcm.seal(src, root / "report.age", [str(identity.to_public())])
            paired_pcm.receive(root / "report.age", root / "report", key, metadata=True)
            self.assertEqual((root / "report").read_bytes(), src.read_bytes())

    def test_reject_swapped_modes_truncated_trailing_or_modified_streams(self):
        def h(data):
            return hashlib.sha256(data).hexdigest()

        spec = {
            "case_order": ["x"],
            "instruments": ["a"],
            "cases": {"x": {"samples": 1, "input_pcm_sha256": "fixed"}},
        }
        values = [bytes([n]) * 8 for n in range(3)]
        buf = b"".join(values)
        report = {
            "device": "cuda",
            "private_pcm": {
                "bytes": 24,
                "sha256": h(buf),
                "streams": ["local", "full", "bounded"],
                "layout": "case/stream/stem/channel/frame:<f4",
            },
            "calibration": {
                "x": {
                    "input_pcm_sha256": "fixed",
                    "local_sha256": {"a": h(values[0])},
                    "modes": {
                        s: {"a": {"output_pcm_sha256": h(x)}}
                        for s, x in zip(["full", "bounded"], values[1:])
                    },
                }
            },
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paired_pcm, "SIZE", 8),
            patch.object(paired_pcm, "manifest", return_value=spec),
        ):
            p = Path(tmp) / "data"
            p.write_bytes(buf)
            paired_pcm.verify_predictions(p, report)
            for bad in (buf[:-1], buf + b"x", buf[:-1] + b"x", values[0] + values[2] + values[1]):
                p.write_bytes(bad)
                report["private_pcm"]["sha256"] = h(bad)
                with self.assertRaises(ValueError):
                    paired_pcm.verify_predictions(p, report)

    def test_receipt_only_contains_expected_manifest(self):
        self.assertEqual(paired_pcm.manifest()["sha256"], paired_pcm.PIN)
        self.assertEqual(paired_pcm.descriptor(), {"bytes": 61713720, "sha256": paired_pcm.PIN})
