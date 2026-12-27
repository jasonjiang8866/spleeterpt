"""Synthetic operator-side checks. No traffic or real private data."""

import hashlib
import io
import json
import stat
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import precision_sender as sender

COMMIT = "a" * 40
EXPERIMENT = "123456-1"
POD = "pod123"
HOST = f"{POD}-8888.proxy.runpod.net"


class SenderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.ticket = self.root / "ticket"
        self.bundle = self.root / "synthetic.bundle"
        self.bundle.write_bytes(b"fixture")
        self.paths = [str(self.bundle), str(self.ticket)]
        self.args = ["send", *self.paths, POD, "--experiment", EXPERIMENT, "--commit", COMMIT]
        self.verify = self.mock("precision_transfer.verify")
        self.upload = self.mock("transfer._upload")
        self.proxies = self.mock("urllib.request.getproxies")
        self.proxies.return_value = {}
        self.mock("urllib.request.proxy_bypass").return_value = False
        self.https = self.mock("http.client.HTTPSConnection")
        self.response = self.https.return_value.getresponse.return_value
        self.response.status = 200
        self.public = sender.prepare(self.bundle, self.ticket)
        self.expected = {"commitment": self.public, "experiment": EXPERIMENT, "commit": COMMIT}
        self.response.read.return_value = json.dumps(self.expected).encode()

    def mock(self, name):
        p = patch(name)
        value = p.start()
        self.addCleanup(p.stop)
        return value

    def test_exclusive_creation_and_public_commitment(self):
        token = self.ticket.read_bytes()
        self.assertEqual(len(token), 64)
        self.assertEqual(stat.S_IMODE(self.ticket.stat().st_mode), 0o600)
        self.assertEqual(hashlib.sha256(token).hexdigest(), self.public)
        with self.assertRaises(FileExistsError):
            sender.prepare(self.bundle, self.ticket)
        self.assertEqual(self.ticket.read_bytes(), token)
        second = self.root / "another"
        output = io.StringIO()
        with redirect_stdout(output):
            sender.main(["prepare", str(self.bundle), str(second)])
        self.assertNotEqual(second.read_bytes(), token)
        self.assertEqual(output.getvalue(), hashlib.sha256(second.read_bytes()).hexdigest() + "\n")
        self.https.assert_not_called()

    def test_unverified_bundle_fails_without_transfer(self):
        self.verify.side_effect = ValueError
        missing = self.root / "absent"
        with self.assertRaises(ValueError):
            sender.prepare(self.bundle, missing)
        self.assertFalse(missing.exists())
        with self.assertRaises(SystemExit):
            sender.main(self.args)
        self.https.assert_not_called()
        self.upload.assert_not_called()

    def test_private_ticket_required(self):
        with (
            patch.object(sender.precision_transfer, "ROOT", self.root),
            self.assertRaises(ValueError),
        ):
            sender.prepare(self.bundle, self.root / "checkout")
        self.ticket.chmod(0o644)
        with self.assertRaises(SystemExit):
            sender.main(self.args)
        self.ticket.chmod(0o600)
        for token in (b"", b"a" * 63, b"z" * 64, b"b" * 64 + b"\n"):
            self.ticket.write_bytes(token)
            with self.assertRaises(SystemExit):
                sender.main(self.args)
        self.ticket.unlink()
        self.ticket.symlink_to(self.bundle)
        with self.assertRaises(SystemExit):
            sender.main(self.args)
        self.assertEqual(self.bundle.read_bytes(), b"fixture")
        self.https.assert_not_called()
        self.upload.assert_not_called()

    def test_reject_untrusted_parameters(self):
        for pod, run, sha in (
            ("x.example", EXPERIMENT, COMMIT),
            ("x/path", EXPERIMENT, COMMIT),
            ("x@other", EXPERIMENT, COMMIT),
            ("x" * 59, EXPERIMENT, COMMIT),
            (POD, "123-2", COMMIT),
            (POD, EXPERIMENT, "abc"),
            (POD, EXPERIMENT, COMMIT.upper()),
        ):
            with self.subTest(pod=pod, run=run, sha=sha), self.assertRaises(ValueError):
                sender.send(self.bundle, self.ticket, pod, experiment=run, commit=sha)
        self.https.assert_not_called()
        self.upload.assert_not_called()

    def test_no_send_for_redirect_or_invalid_receipt(self):
        duplicate = json.dumps(self.expected)[:-1] + ', "experiment": "123456-1"}'
        for status, body in (
            (302, json.dumps(self.expected)),
            (201, json.dumps(self.expected)),
            (200, "{}"),
            (200, "not JSON"),
            (200, duplicate),
            (200, " " * 1025 + json.dumps(self.expected)),
            (200, json.dumps(self.expected | {"extra": True})),
            (200, json.dumps(self.expected | {"commitment": "b" * 64})),
            (200, json.dumps(self.expected | {"experiment": "123457-1"})),
            (200, json.dumps(self.expected | {"commit": "c" * 40})),
        ):
            self.response.status = status
            self.response.read.return_value = body.encode()
            with self.subTest(status=status, body=body), self.assertRaises(SystemExit):
                sender.main(self.args)
            self.https.return_value.close.assert_called_once()
            self.https.reset_mock()
        self.upload.assert_not_called()

    def test_send_once_with_matching_identity(self):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            sender.main(self.args)
        self.assertEqual(output.getvalue(), "")
        self.https.assert_called_once_with(HOST, timeout=20)
        self.https.return_value.request.assert_called_once_with("GET", "/ready-upload")
        self.https.return_value.close.assert_called_once()
        self.response.read.assert_called_once_with(1025)
        self.upload.assert_called_once_with(
            f"https://{HOST}/restore",
            self.ticket.read_text(),
            self.bundle,
            sender.precision_transfer.descriptor(),
            connect=sender._connect,
        )

    def test_https_route_uses_configured_proxy_even_for_upload(self):
        self.proxies.return_value = {"https": "http://proxy.example:3128"}
        sender.main(self.args)
        self.https.assert_called_once_with("proxy.example", 3128, timeout=20)
        self.https.return_value.set_tunnel.assert_called_once_with(HOST, port=443)
        self.assertIs(self.upload.call_args.kwargs["connect"], sender._connect)
        self.proxies.return_value = {"https": "file:///invalid"}
        with self.assertRaises(SystemExit):
            sender.main(self.args)
        self.upload.assert_called_once()

    def test_http_conflict_only_discloses_safe_fields(self):
        self.response.status = 409
        for value, safe in (
            ("worker-stopped", "worker-stopped"),
            ("wrong-offset", "wrong-offset"),
            (self.ticket.read_text(), "unknown"),
            (None, "unknown"),
        ):
            with self.subTest(safe=safe):
                self.response.status = 200

                def reject(*args, value=value, **kwargs):
                    self.response.status = 409
                    self.response.getheader.return_value = value
                    raise sender.transfer.UploadRejected(self.response, 8388608)

                self.upload.side_effect = reject
                with self.assertRaises(SystemExit) as err:
                    sender.main(self.args)
                self.assertEqual(
                    str(err.exception),
                    f"Restore upload HTTP 409, 8388608 bytes acknowledged, {safe}",
                )
                self.upload.assert_called_once()
                self.upload.reset_mock()

    def test_upload_failure_is_redacted_and_never_retried(self):
        self.upload.side_effect = RuntimeError(HOST + self.ticket.read_text())
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output), self.assertRaises(SystemExit) as err:
            sender.main(self.args)
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(str(err.exception), "Private send failed (RuntimeError)")
        self.upload.assert_called_once()
        self.https.assert_called_once()
