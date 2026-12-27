"""Exercise the isolated upload ticket and both relay roles on loopback only."""

import hashlib
import http.client
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import precision_status as status
import worker
from gpu_profile import ADA, MIG24


def sha(value):
    return hashlib.sha256(value).hexdigest()


TICKET = "a2" * 32
CONTROL = "synthetic-test-controller"
PAYLOAD = b"synthetic calibration data"
IDENTITY = b"x" * 74
ENV = {
    "SPT_TASK": "benchmark",
    "SPT_BENCHMARK_PROFILE": "paired",
    "SPT_PRECISION_PAIR": "true",
    "SPT_RELAY_COMMITMENT": sha(TICKET.encode("ascii")),
    "SPT_EXPERIMENT": "678-1",
    "SPT_COMMIT": "e" * 40,
    "SPT_GPU_ID": ADA,
}


class RelayServiceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.slot = Path(self.directory.name) / "restore.tar"
        for ctx in (
            patch.dict(os.environ, ENV, clear=True),
            patch.object(worker, "RESTORE_FILE", self.slot),
            patch.object(worker, "TOKEN", CONTROL),
            patch.object(worker, "RESULT", {"status": "running", "precision_boot": "start-study"}),
            patch.object(worker, "progress", return_value=None),
            patch(
                "precision_transfer.descriptor",
                return_value={"bytes": len(PAYLOAD), "sha256": sha(PAYLOAD)},
            ),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.root = self.slot.parent
        status.mark(self.root, status.READY)
        self.server = worker.ThreadingHTTPServer(("127.0.0.1", 0), worker.Handler)
        thread = threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(self.server.shutdown)

    def request(self, path, status, token=None, data=None):
        headers = {} if token is None else {"Authorization": "Bearer " + token}
        client = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            client.request("GET" if data is None else "PUT", path, data, headers)
            response = client.getresponse()
            self.conflict = response.getheader("X-Precision-Conflict")
            content = response.read()
            self.assertEqual(response.status, status)
            for secret in (TICKET.encode(), CONTROL.encode(), IDENTITY, PAYLOAD):
                self.assertNotIn(secret, content)
            if status in {200, 201}:
                return json.loads(content)
        finally:
            client.close()

    def test_no_private_traffic_until_subprocess_waits_for_input(self):
        for phase in status.BOOT[:-1]:
            with patch.dict(worker.RESULT, precision_boot=phase):
                self.request("/ready-upload", 409)
                self.request("/restore", 409, TICKET, PAYLOAD)
                self.assertEqual(self.conflict, "not-ready")
                self.assertEqual(self.request("/result", 200, CONTROL)["precision_stage"], phase)
        (self.root / "precision.stage").unlink()
        self.request("/ready-upload", 409)
        for phase in status.STUDY:
            if phase == status.READY:
                continue
            status.mark(self.root, phase)
            self.request("/ready-upload", 409)
            self.request("/restore", 409, TICKET, PAYLOAD)
            with patch.dict(os.environ, SPT_GPU_ID=MIG24, SPT_RELAY_IDENTITY_SHA256=sha(IDENTITY)):
                self.request("/restore", 409, CONTROL, IDENTITY)
                self.assertEqual(self.conflict, "not-ready")
        (self.root / "precision.stage").write_text(TICKET)
        self.assertEqual(self.request("/result", 200, CONTROL)["precision_stage"], "unknown")
        self.request("/ready-upload", 409)
        self.assertFalse(self.slot.exists())

    def test_failed_bootstrap_reports_only_bounded_labels(self):
        (self.root / "precision.stage").unlink()

        def spawn(cmd, **kw):
            failed = "torch==2.8.0" in cmd
            if failed:
                self.request("/ready-upload", 409)
                self.request("/restore", 409, TICKET, PAYLOAD)
                self.assertEqual(self.conflict, "not-ready")
                print("No space left on device", TICKET, CONTROL, file=kw["stdout"])
            return Mock(wait=lambda **kwargs: 1 if failed else 0)

        with (
            patch.dict(os.environ, SPT_EXPIRY="3000000000"),
            patch.object(worker, "Path", side_effect=lambda n: self.root / Path(n).name),
            patch.object(worker.subprocess, "Popen", side_effect=spawn),
        ):
            worker.run()
        self.request("/restore", 409, TICKET, PAYLOAD)
        self.assertEqual(self.conflict, "worker-stopped")
        result = self.request("/result", 200, CONTROL)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["precision_stage"], "install-torch")
        self.assertEqual(result["precision_signal"], "disk-full")
        self.assertNotIn("log_tail", result)
        self.assertFalse(self.slot.exists())

    def test_scoped_receiver_and_one_time_receipt(self):
        self.assertEqual(
            self.request("/ready-upload", 200),
            {
                "commitment": ENV["SPT_RELAY_COMMITMENT"],
                "commit": ENV["SPT_COMMIT"],
                "experiment": "678-1",
            },
        )
        for path in ("/result", "/checkpoint?offset=0&length=1&probe=1"):
            self.request(path, 401, TICKET)
            self.request(path, 200, CONTROL)
        self.assertNotIn("precision_uploaded", self.request("/result", 200, CONTROL))
        for bad in (None, CONTROL, "bogus", "f" * 64, ENV["SPT_RELAY_COMMITMENT"]):
            self.request("/restore", 401, bad, PAYLOAD)
        self.request("/restore?offset=1", 409, TICKET, PAYLOAD)
        self.assertEqual(self.conflict, "wrong-offset")
        first = self.request("/restore?offset=0", 201, TICKET, PAYLOAD[:9])
        self.assertEqual(first, {"received": 9})
        self.request("/ready-upload", 409)
        self.assertNotIn("precision_uploaded", self.request("/result", 200, CONTROL))
        done = self.request("/restore?offset=9", 201, TICKET, PAYLOAD[9:])
        self.assertEqual(done, {"received": len(PAYLOAD), "sha256": sha(PAYLOAD)})
        self.assertEqual(self.slot.read_bytes(), PAYLOAD)
        self.slot.unlink()
        self.request("/restore", 409, TICKET, PAYLOAD)
        self.assertEqual(self.conflict, "slot-closed")
        self.request("/ready-upload", 409)
        self.assertTrue(self.request("/result", 200, CONTROL)["precision_uploaded"])
        worker.RESULT = {"status": "passed", "report": {}}
        self.assertTrue(self.request("/result", 200, CONTROL)["precision_uploaded"])

    def test_corrupt_upload_has_no_receipt(self):
        self.request("/restore", 400, TICKET, b"!" * len(PAYLOAD))
        self.assertEqual(list(self.root.iterdir()), [self.root / "precision.stage"])
        self.assertNotIn("precision_uploaded", self.request("/result", 200, CONTROL))

    def test_consumer_requires_controller_and_pinned_identity(self):
        with patch.dict(os.environ, SPT_GPU_ID=MIG24, SPT_RELAY_IDENTITY_SHA256=sha(IDENTITY)):
            self.request("/ready-upload", 401)
            self.request("/restore", 401, TICKET, IDENTITY)
            self.request("/restore", 409, CONTROL, IDENTITY + b"x")
            self.assertEqual(self.conflict, "bad-length")
            self.request("/restore", 400, CONTROL, b"y" * 74)
            self.assertFalse(self.slot.exists())
            self.request("/restore", 201, CONTROL, IDENTITY)
            self.assertEqual(self.slot.read_bytes(), IDENTITY)
            self.slot.unlink()
            self.request("/restore", 409, CONTROL, IDENTITY)
            self.assertNotIn("precision_uploaded", self.request("/result", 200, CONTROL))

    def test_invalid_configuration_is_closed(self):
        for change in (
            {"SPT_TASK": "recovery-resume"},
            {"SPT_BENCHMARK_PROFILE": "four-stem"},
            {"SPT_PRECISION_PAIR": "false"},
            {"SPT_GPU_ID": "other"},
            {"SPT_GPU_ID": MIG24},
            {"SPT_RELAY_COMMITMENT": "BAD"},
            {"SPT_EXPERIMENT": "678-2"},
            {"SPT_COMMIT": "a" * 41},
        ):
            with self.subTest(change=change), patch.dict(os.environ, change):
                self.request("/ready-upload", 401)
                self.request("/restore", 403, TICKET, PAYLOAD)
                self.request("/restore", 403, CONTROL, PAYLOAD)
        with patch.object(worker, "RESULT", {"status": "failed"}):
            self.request("/ready-upload", 409)
            self.request("/restore", 409, TICKET, PAYLOAD)
        self.assertFalse(self.slot.exists())

    def test_dependency_is_relay_only(self):
        (self.root / "precision.stage").unlink()
        for relay in (True, False):
            env = {**ENV, "SPT_EXPIRY": "3000000000"}
            if not relay:
                del env["SPT_RELAY_COMMITMENT"]
            root = self.slot.parent
            (root / "report.json").write_text("{}")
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(
                    worker, "Path", side_effect=lambda name, root=root: root / Path(name).name
                ),
                patch.object(
                    worker.subprocess, "Popen", return_value=Mock(wait=lambda **_: 0)
                ) as mock,
            ):
                worker.run()
            calls = [c.args[0] for c in mock.call_args_list]
            install = next(c for c in calls if ".[verify]" in c)
            self.assertEqual("pyrage==1.3.0" in install, relay)
            self.assertLess(
                calls.index(install), next(i for i, c in enumerate(calls) if "check" in c)
            )
