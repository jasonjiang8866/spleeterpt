"""Exercise the two-controller sequence and encryption without provider calls."""

import hashlib
import importlib.util
import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import benchmark_control as controller
import precision_relay as relay
import precision_transfer as transfer
import precision_worker as worker
from gpu_profile import ADA, MIG24
from test_benchmark_control import Fake
from test_precision_control import PAIR


@unittest.skipUnless(importlib.util.find_spec("pyrage"), "requires pyrage")
class RelayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = {
            **PAIR,
            "RUNNER_TEMP": directory.name,
            "SPT_PAIR_BOTH": "true",
            relay.COMMITMENT: "f" * 64,
        }
        ctx = patch.dict(os.environ, env, clear=True)
        ctx.start()
        self.addCleanup(ctx.stop)
        relay.generate()
        self.key = relay.identity_path()

    def test_inputs_exclude_signed_mode_and_key_reuse(self):
        self.assertEqual(transfer.prepare(), ("4090", self.key))
        self.assertEqual(self.key.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            relay.generate()
        for extra in (
            {"SPT_PRECISION_INPUT_URL": "signed"},
            {relay.COMMITMENT: "bogus"},
            {"SPT_PAIR_BOTH": "false"},
        ):
            with patch.dict(os.environ, extra), self.assertRaises(ValueError):
                transfer.prepare()
        transfer.location().touch()
        with self.assertRaises(ValueError):
            transfer.prepare()

    def run_device(self, api, *, bad=False, fail_at=None, signal="untrusted-secret"):
        first = api.gpu == ADA
        target = "4090" if first else "blackwell"
        result = {
            "status": "passed",
            "report": {
                "relay": {
                    "commitment": os.environ[relay.COMMITMENT],
                    "state": "written" if first else "consumed",
                    "ciphertext_sha256": ("d" if bad else "c") * 64,
                }
            },
        }
        replies = [{"status": "running", "precision_stage": "install-torch"}]
        if fail_at:
            replies.append(
                {
                    "status": "failed",
                    "precision_stage": fail_at,
                    "precision_signal": signal,
                    "log_tail": "untrusted-secret",
                }
            )
        replies.append({"status": "running", "precision_stage": "await-input"})
        if first:
            replies.append({"status": "running", "precision_uploaded": True})
        replies.append(result)
        log = io.StringIO()
        self.log = log
        with (
            patch.dict(os.environ, SPT_PAIRED_TARGET=target),
            patch.object(controller, "ensure_global", return_value={"id": "volume"}),
            patch.object(controller, "resolve_image", return_value="image"),
            patch.object(controller, "mig_regions", return_value=["US-PA-1"]),
            patch.object(controller, "check", return_value={}),
            patch.object(controller.time, "sleep"),
            patch.object(controller, "request", side_effect=replies),
            patch("transfer.probe_transfer") as probe,
            patch("transfer._upload") as upload,
            patch("precision_transfer.upload") as legacy,
            patch("precision_transfer.retrieve") as verify,
            redirect_stdout(log),
        ):
            self.probe = probe
            self.upload = upload
            controller.launch(api)
        self.assertEqual(api.items, [])
        self.assertEqual([c[1] for c in api.calls], ["POST", "GET", "DELETE"])
        probe.assert_called_once()
        if first:
            self.assertLess(
                log.getvalue().index("Precision stage: await-input"),
                log.getvalue().index("Ready for the private calibration upload"),
            )
        verify.assert_called_once()
        legacy.assert_not_called()
        path = self.root / ("paired-" + target) / "provision.json"
        meta = json.loads(path.read_text())
        for field in ("measurement_verified", "relay_transfer_confirmed", "cleanup_confirmed"):
            self.assertIs(meta[field], True)
        payload = api.calls[0][2]["env"]
        self.assertNotIn("RUNPOD_API_KEY", payload)
        self.assertNotIn(
            self.key.read_text(), log.getvalue() + json.dumps(payload) + path.read_text()
        )
        if first:
            upload.assert_not_called()
            self.assertTrue(payload["SPT_RELAY_RECIPIENT"].startswith("age1"))
            self.assertNotIn("SPT_RELAY_IDENTITY_SHA256", payload)
        else:
            upload.assert_called_once_with(
                "https://abc-8888.proxy.runpod.net/restore",
                payload["SPT_RESULT_TOKEN"],
                self.key,
                relay.identity_descriptor(self.key),
            )
            self.assertNotIn("SPT_RELAY_RECIPIENT", payload)
            self.assertEqual(payload["SPT_RELAY_CIPHERTEXT_SHA256"], "c" * 64)
        return path

    def test_no_handoff_before_preparation_and_no_false_cleanup_claim(self):
        first = Fake(gpu=ADA)
        with self.assertRaisesRegex(RuntimeError, "worker stopped"):
            self.run_device(first, fail_at="cuda")
        self.probe.assert_not_called()
        self.upload.assert_not_called()
        self.assertEqual([x[1] for x in first.calls], ["POST", "GET", "DELETE"])
        self.assertFalse(first.items)
        with redirect_stdout(self.log):
            relay.summarize()
        result = self.log.getvalue()
        self.assertIn("failed at cuda", result)
        self.assertNotIn("untrusted-secret", result)
        self.assertNotIn("Ready for the private", result)
        self.assertNotIn("warning", result)
        self.assertIn("before the encrypted object", result)

    def test_environment_rejection_has_bounded_signal_and_confirms_cleanup(self):
        first = Fake(gpu=ADA)
        with self.assertRaisesRegex(RuntimeError, "worker stopped"):
            self.run_device(first, fail_at="check-environment", signal="env-pod")
        self.probe.assert_not_called()
        self.upload.assert_not_called()
        self.assertEqual([x[1] for x in first.calls], ["POST", "GET", "DELETE"])
        self.assertFalse(first.items)
        with redirect_stdout(self.log):
            relay.summarize()
        text = self.log.getvalue()
        self.assertIn("failed at check-environment (signal env-pod)", text)
        self.assertIn("deletion confirmed True", text)
        self.assertNotIn("untrusted-secret", text)
        self.assertNotIn("Ready for the private", text)

    def test_failed_cuda_probe_is_reported_before_transfer_and_cleanup(self):
        first = Fake(gpu=ADA)
        with self.assertRaisesRegex(RuntimeError, "worker stopped"):
            self.run_device(first, fail_at="cuda", signal="cuda-memory-mismatch")
        self.probe.assert_not_called()
        self.upload.assert_not_called()
        self.assertEqual([call[1] for call in first.calls], ["POST", "GET", "DELETE"])
        self.assertFalse(first.items)
        with redirect_stdout(self.log):
            relay.summarize()
        text = self.log.getvalue()
        self.assertIn("failed at cuda (signal cuda-memory-mismatch)", text)
        self.assertNotIn("untrusted-secret", text)
        self.assertNotIn("Ready for the private", text)
        self.assertIn("deletion confirmed True", text)

    def test_blackwell_boot_failure_preserves_pending_cleanup_warning(self):
        self.run_device(Fake(gpu=ADA))
        second = Fake(gpu=MIG24)
        with self.assertRaisesRegex(RuntimeError, "worker stopped"):
            self.run_device(second, fail_at="untrusted-secret")
        self.probe.assert_not_called()
        self.upload.assert_not_called()
        with redirect_stdout(self.log):
            relay.summarize()
        self.assertIn("warning", self.log.getvalue())
        self.assertNotIn("untrusted-secret", self.log.getvalue())
        self.assertIn("failed at unknown", self.log.getvalue())

    def test_pair_is_bound_to_one_verified_receipt(self):
        receipt = self.run_device(Fake(gpu=ADA))
        saved = json.loads(receipt.read_text())
        for field, bad in (
            ("relay_experiment", "1-1"),
            ("relay_commitment", "e" * 64),
            ("relay_identity_sha256", "b" * 64),
            ("relay_state", "consumed"),
            ("measurement_verified", False),
            ("cleanup_confirmed", False),
        ):
            second = Fake(gpu=MIG24)
            receipt.write_text(json.dumps({**saved, field: bad}))
            with self.subTest(field=field), self.assertRaises((RuntimeError, ValueError)):
                self.run_device(second)
            self.assertEqual(second.calls, [])
        receipt.write_text(json.dumps(saved))
        self.run_device(Fake(gpu=MIG24))

    def test_budget_and_cleanup_summary(self):
        for key, value in (
            ("benchmark_budget.LEASE_SECONDS", 3601),
            ("benchmark_budget.RATE_CAP", 0.70),
            ("gpu_profile.ADA_BLOCK6_RATE_CAP", 0.91),
        ):
            with patch(key, value), self.assertRaises(ValueError):
                relay.check_limits()
        receipt = self.run_device(Fake(gpu=ADA))
        log = io.StringIO()
        with redirect_stdout(log):
            relay.summarize()
        self.assertIn("warning", log.getvalue())
        self.assertIn("c" * 64, log.getvalue())
        self.assertNotIn(self.key.read_text(), log.getvalue())
        saved = json.loads(receipt.read_text())
        receipt.write_text(json.dumps({**saved, "compute_cost_upper_estimate_usd": 0.91}))
        api = Fake(gpu=MIG24)
        with self.assertRaises(ValueError):
            self.run_device(api)
        self.assertEqual(api.calls, [])
        receipt.write_text(json.dumps(saved))
        self.run_device(api)
        log = io.StringIO()
        with redirect_stdout(log):
            relay.summarize()
        self.assertNotIn("warning", log.getvalue())
        self.assertNotIn("c" * 64, log.getvalue())
        self.assertIn("removal confirmed", log.getvalue())

    def test_receipt_mismatch_releases_second_gpu_without_retry(self):
        self.run_device(Fake(gpu=ADA))
        second = Fake(gpu=MIG24)
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.run_device(second, bad=True)
        self.assertEqual([c[1] for c in second.calls], ["POST", "GET", "DELETE"])
        self.assertEqual(second.items, [])
        meta = json.loads((self.root / "paired-blackwell/provision.json").read_text())
        self.assertNotIn("measurement_verified", meta)
        self.assertTrue(meta["cleanup_confirmed"])

    def test_workers_exchange_only_ciphertext(self):
        data = b"first-second"
        spec = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        source = {"source": {"audio_sha256": hashlib.sha256(data[6:]).hexdigest()}}
        mount = self.root / "mount"
        mount.mkdir()
        experiment = "456-1"
        deadline = time.time() + 300
        for target, gpu in (("4090", ADA), ("blackwell", MIG24)):
            work = self.root / ("paired-" + target)
            work.mkdir()
            params, meta = relay.provision(target, self.key, experiment)
            params.update(SPT_GPU_ID=gpu, SPT_EXPERIMENT=experiment)
            (work / "restore.tar").write_bytes(data if gpu == ADA else self.key.read_bytes())
            with (
                patch.dict(os.environ, params),
                patch.object(worker, "GLOBAL", mount),
                patch.object(worker, "WORKSPACE", work),
                patch.object(worker, "descriptor", return_value=spec),
                patch("precision_volume.descriptor", return_value=spec),
                patch.object(worker, "frozen_manifest", return_value=source),
                patch.object(worker, "SIZE", 6),
                patch.object(worker, "verify_reference") as verify,
            ):
                frozen, audio = worker.private_inputs(work, deadline)
                verify.assert_called_once_with(frozen)
                self.assertEqual(frozen.read_bytes() + audio.read_bytes(), data)
                self.assertFalse((work / "restore.tar").exists())
                report = {"experiment": experiment}
                worker.finish(
                    report, work / "result", work / "report", target, frozen, audio, deadline
                )
                relay.receipt(
                    target, {"report": json.loads((work / "report").read_text())}, params, meta
                )
            meta.update(
                measurement_verified=True,
                cleanup_confirmed=True,
                compute_cost_upper_estimate_usd=0.1,
            )
            (work / "provision.json").write_text(json.dumps(meta))
            if gpu == ADA:
                (sealed,) = mount.iterdir()
                self.assertNotIn(data, sealed.read_bytes())
        self.assertEqual(list(mount.iterdir()), [])
