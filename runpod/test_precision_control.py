"""Offline controls for the aggregate-only paired precision study."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import benchmark_control as controller
import worker
from gpu_profile import ADA, MIG24
from test_benchmark_control import ENV, Fake

PAIR = {
    **ENV,
    "GITHUB_EVENT_NAME": "workflow_dispatch",
    "SPT_BENCHMARK_PROFILE": "paired",
    "SPT_PRECISION_PAIR": "true",
    "SPT_PAIRED_TARGET": "4090",
}


class PrecisionControllerTests(unittest.TestCase):
    def test_reject_before_compute(self):
        for change in (
            {"SPT_BENCHMARK_PROFILE": "five-stem"},
            {"SPT_PRECISION_PAIR": "typo"},
            {"SPT_CONFIRM_BENCHMARK": "false"},
            {"SPT_ALLOW_4090_FALLBACK": "true"},
            {"SPT_FFT_BATCH_STUDY": "true"},
            {"SPT_CUDA_PRECISION_STUDY": "true"},
            {"GITHUB_REF": "refs/heads/test"},
            {"GITHUB_EVENT_NAME": "pull_request"},
            {"GITHUB_RUN_ATTEMPT": "2"},
        ):
            api = Fake()
            with (
                self.subTest(change=change),
                patch.dict(os.environ, PAIR | change, clear=True),
                self.assertRaises((ValueError, RuntimeError)),
            ):
                controller.launch(api)
            self.assertEqual(api.calls, [])

    def launch(self, root, api, *, precision=True, fault=None, both=False):
        target = "4090" if api.gpu == ADA else "blackwell"
        env = {**PAIR, "SPT_PAIRED_TARGET": target, "SPT_PAIR_BOTH": str(both).lower()}
        if not precision:
            env.pop("SPT_PRECISION_PAIR")
            env["SPT_RECIPIENT"] = "public"
        bundle = root / ("bundle" if precision else "frozen.pcm")
        outcome = {"status": "passed"}
        trace = Mock()
        for stage in ("probe", "upload", "retrieve"):
            if fault == stage:
                getattr(trace, stage).side_effect = RuntimeError(stage)
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(controller, "ensure_global", return_value={"id": "volume"}),
            patch.object(controller, "resolve_image", return_value="image"),
            patch.object(controller, "mig_regions", return_value=["US-PA-1"]),
            patch.object(controller, "check", return_value={}) as budget,
            patch.object(controller.time, "sleep"),
            patch.object(controller, "request", side_effect=[{"status": "running"}, outcome]),
            patch("precision_transfer.prepare", return_value=(target, bundle)) as prep,
            patch("precision_transfer.upload", trace.upload),
            patch("precision_transfer.retrieve", trace.retrieve),
            patch("paired_control.prepare", return_value=(target, bundle)) as legacy_prep,
            patch("transfer.probe_transfer", trace.probe),
            patch("transfer.upload_reference") as legacy_upload,
            patch("paired_control.retrieve") as legacy_retrieve,
            redirect_stdout(io.StringIO()),
        ):
            controller.launch(api)
        self.assertEqual(api.items, [])
        self.assertEqual([c[1] for c in api.calls], ["POST", "GET", "DELETE"])
        budget.assert_called_once()
        payload = api.calls[0][2]
        self.assertEqual(payload["gpu"]["id"], api.gpu)
        self.assertEqual(payload["gpu"]["minCudaVersion"], "12.8")
        for name in ("RUNPOD_API_KEY", "SPT_RECIPIENT", "RUNNER_TEMP"):
            self.assertNotIn(name, payload["env"])
        receipt = root / ("paired-" + target)
        meta = json.loads((receipt / "provision.json").read_text())
        self.assertIs(meta["cleanup_confirmed"], True)
        self.assertIs(meta["reference_delivered"], True)
        if precision:
            command = payload["cmd"][0]
            self.assertLess(command.index("unset RUNPOD_API_KEY;"), command.index("git clone"))
            self.assertEqual(payload["env"]["SPT_PRECISION_PAIR"], "true")
            self.assertIs(meta["measurement_verified"], True)
            self.assertNotIn("private_export_verified", meta)
            self.assertNotIn("recipient", meta)
            prep.assert_called_once_with()
            legacy_prep.assert_not_called()
            legacy_upload.assert_not_called()
            legacy_retrieve.assert_not_called()
            self.assertEqual([c[0] for c in trace.mock_calls], ["probe", "upload", "retrieve"])
            url = "https://abc-8888.proxy.runpod.net/"
            token = payload["env"]["SPT_RESULT_TOKEN"]
            trace.probe.assert_called_once_with(url + "checkpoint", token)
            trace.upload.assert_called_once_with(url + "restore", token, bundle)
            self.assertEqual(trace.retrieve.call_args.args[:2], (outcome, receipt))
            self.assertEqual(trace.retrieve.call_args.args[3], "456-1")
        else:
            self.assertNotIn("unset RUNPOD_API_KEY;", payload["cmd"][0])
            self.assertNotIn("SPT_PRECISION_PAIR", payload["env"])
            self.assertIs(meta["private_export_verified"], True)
            self.assertNotIn("measurement_verified", meta)
            self.assertEqual(meta["recipient"], "public")
            prep.assert_not_called()
            trace.upload.assert_not_called()
            trace.retrieve.assert_not_called()
            legacy_prep.assert_called_once_with()
            legacy_upload.assert_called_once()
            legacy_retrieve.assert_called_once()
        return receipt

    def test_legacy_pair_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.launch(Path(tmp), Fake(), precision=False)

    def test_second_device_requires_verified_first_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self.launch(root, Fake(gpu=ADA, rate=0.90), both=True) / "provision.json"
            saved = first.read_text()
            first.write_text(json.dumps({**json.loads(saved), "measurement_verified": False}))
            second = Fake(gpu=MIG24)
            with self.assertRaises(RuntimeError):
                self.launch(root, second, both=True)
            self.assertEqual(second.calls, [])
            first.write_text(saved)
            self.launch(root, second, both=True)

    def test_transfer_and_result_errors_cleanup_without_retry(self):
        for fault in ("probe", "upload", "retrieve"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp:
                api = Fake(gpu=ADA)
                with self.assertRaisesRegex(RuntimeError, fault):
                    self.launch(Path(tmp), api, fault=fault)
                self.assertEqual([c[1] for c in api.calls], ["POST", "GET", "DELETE"])
                self.assertEqual(api.items, [])
                meta = json.loads((Path(tmp) / "paired-4090/provision.json").read_text())
                self.assertNotIn("measurement_verified", meta)
                self.assertIs(meta["cleanup_confirmed"], True)


class PrecisionWorkerTests(unittest.TestCase):
    def test_restore_uses_selected_descriptor_without_network(self):
        data = b"synthetic calibration bundle"
        spec = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for enabled in (True, False):
            env = {"SPT_TASK": "benchmark", "SPT_BENCHMARK_PROFILE": "paired"}
            if enabled:
                env["SPT_PRECISION_PAIR"] = "true"
            with (
                self.subTest(enabled=enabled),
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(os.environ, env, clear=True),
                patch.object(worker, "TOKEN", "example"),
                patch.object(worker, "RESTORE_FILE", Path(tmp) / "restore.tar"),
                patch("precision_transfer.descriptor", return_value=spec) as study,
                patch("paired_pcm.descriptor", return_value=spec) as legacy,
            ):
                request = Mock(path="/restore?offset=0", rfile=io.BytesIO(data))
                request.headers = {
                    "Authorization": "Bearer example",
                    "Content-Length": str(len(data)),
                }
                worker.Handler.do_PUT(request)
                request.send_response.assert_called_once_with(201)
                self.assertEqual(worker.RESTORE_FILE.read_bytes(), data)
                self.assertEqual(study.call_count, int(enabled))
                self.assertEqual(legacy.call_count, int(not enabled))

    def test_no_credential_or_log_tail_in_worker_report(self):
        for switch, script in (("true", "precision_worker"), ("false", "paired_worker")):
            env = {
                "SPT_TASK": "benchmark",
                "SPT_BENCHMARK_PROFILE": "paired",
                "SPT_PRECISION_PAIR": switch,
                "SPT_EXPIRY": "3000000000",
                "SPT_RESULT_TOKEN": "example",
                "RUNPOD_API_KEY": "synthetic-pod-key",
            }
            with (
                self.subTest(switch=switch),
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(os.environ, env, clear=True),
                patch.object(worker, "Path", side_effect=lambda p: Path(tmp) / Path(p).name),
                patch.object(worker, "RESULT", {}),
                patch.object(
                    worker.subprocess, "Popen", return_value=Mock(wait=lambda **_: 0)
                ) as process,
            ):
                (Path(tmp) / "report.json").write_text("{}")
                worker.run()
                self.assertEqual(worker.RESULT, {"status": "passed", "report": {}})
                self.assertIn("runpod/" + script + ".py", process.call_args.args[0])
                self.assertTrue(any(".[verify]" in c.args[0] for c in process.call_args_list))
                for c in process.call_args_list:
                    self.assertNotIn("RUNPOD_API_KEY", c.kwargs["env"])
                    self.assertNotIn("SPT_RESULT_TOKEN", c.kwargs["env"])
                    self.assertEqual(c.kwargs["env"]["TF_ENABLE_ONEDNN_OPTS"], "0")


if __name__ == "__main__":
    unittest.main()
