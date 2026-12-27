"""The paid path must reject missing or invalid inputs before compute."""

import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import global_inputs
import precision_transfer as tx
import precision_worker

ENV = {
    "GITHUB_EVENT_NAME": "workflow_dispatch",
    "GITHUB_REF": "refs/heads/main",
    "GITHUB_RUN_ATTEMPT": "1",
    "SPT_PAIRED_TARGET": "4090",
    "SPT_CONFIRM_BENCHMARK": "true",
    "SPT_PRECISION_PAIR": "true",
    "SPT_PAIR_BOTH": "true",
    "SPT_BENCHMARK_PROFILE": "paired",
}


def archived(path):
    return json.loads((tx.ROOT / "docs/results" / path).read_text())


class TransferTests(unittest.TestCase):
    def test_both_ends_pin_validation_and_exclude_training_before_dispatch(self):
        # Independent receipts, never a value taken from the code under test.
        self.assertEqual(precision_worker.PREFIX, "step90-validation-v1")
        self.assertEqual(precision_worker.PREFIX, global_inputs.PREFIX)
        calibration = archived("cuda-precision-20261124/provenance.json")["source_audio"]
        self.assertIs(calibration["test_pool_used"], False)
        expected = calibration["snapshot_sha256"]
        for path in ("separator-benchmark-41277234620.json", "vocal-benchmark-41281557441.json"):
            evidence = archived(path)["storage"]
            self.assertEqual(evidence["verified_audio_files"], 50)
            self.assertIs(evidence["test_pool_used"], False)
            self.assertEqual(evidence["snapshot_sha256"], expected)
        training = archived("convergence-pilot-41290811204.json")["storage"]
        self.assertEqual(training["verified_audio_files"], 500)
        self.assertNotEqual(expected, training["snapshot_sha256"])
        self.assertEqual(tx.VALIDATION_SNAPSHOT_SHA256, expected)
        self.assertEqual(precision_worker.VALIDATION_SNAPSHOT_SHA256, expected)

    def test_pins_and_no_fallback(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, ENV | {"RUNNER_TEMP": tmp}, clear=True),
        ):
            self.assertEqual(tx.descriptor()["bytes"], tx.SIZE + 262867)
            for key in ENV:
                with (
                    self.subTest(key=key),
                    patch.dict(os.environ, {key: "wrong"}),
                    patch.object(tx, "verify") as check,
                    self.assertRaises(ValueError),
                ):
                    tx.prepare()
                check.assert_not_called()
            with self.assertRaises(ValueError):
                tx.prepare()
            with patch.object(tx, "verify") as check:
                self.assertEqual(tx.prepare(), ("4090", Path(tmp) / "precision.bundle"))
                check.assert_called_once()
            tx.location().write_bytes(b"short")
            with patch("transfer._upload") as send, self.assertRaises(ValueError):
                tx.upload("url", "token", tx.location())
            send.assert_not_called()

    def test_invalid_private_object(self):
        with patch("urllib.request.build_opener") as opener:
            for url in (
                "",
                "https://bad/?x",
                "https://storage.amazonaws.com",
                "http://storage.amazonaws.com/?x",
                "https://storage.amazonaws.com.evil/?x",
                "https://a:b@x.blob.core.windows.net/?sig=x",
            ):
                with (
                    self.subTest(url=url),
                    patch.dict(os.environ, SPT_PRECISION_INPUT_URL=url),
                    self.assertRaises(ValueError),
                ):
                    tx.stage()
            opener.assert_not_called()
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(
                    os.environ,
                    RUNNER_TEMP=tmp,
                    SPT_PRECISION_INPUT_URL="https://bucket.s3.amazonaws.com/object?sig=secret",
                ),
            ):
                response = io.BytesIO(b"short")
                response.status = 200
                response.headers = {"Content-Length": str(tx.LENGTH)}
                opener.return_value.open.return_value = response
                with self.assertRaises(ValueError):
                    tx.stage()
                self.assertFalse(tx.location().exists())
                self.assertNotIn("SPT_PRECISION_INPUT_URL", os.environ)

    def test_identity_and_verifier_required(self):
        verifier = Mock()
        module = types.SimpleNamespace(validate=verifier)
        meta = {"commit": "a" * 40, "gpu_id": "card", "global_volume_id": "v", "pod_id": "p"}
        report = {
            "source_commit": meta["commit"],
            "global_volume_id": "v",
            "pod_id": "p",
            "experiment": "r",
            "snapshot_sha256": archived("cuda-precision-20261124/provenance.json")["source_audio"][
                "snapshot_sha256"
            ],
            "transfer": tx.descriptor(),
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, compare_cuda_precision=module),
        ):
            root = Path(tmp)
            for field in report:
                with self.subTest(field=field), self.assertRaises(ValueError):
                    tx.retrieve(
                        {"status": "passed", "report": report | {field: "unexpected"}},
                        root,
                        meta,
                        "r",
                    )
            training = archived("convergence-pilot-41290811204.json")["storage"]["snapshot_sha256"]
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                tx.retrieve(
                    {"status": "passed", "report": report | {"snapshot_sha256": training}},
                    root,
                    meta,
                    "r",
                )
            verifier.assert_not_called()
            valid = {"status": "passed", "report": report}
            verifier.side_effect = ValueError
            with self.assertRaises(ValueError):
                tx.retrieve(valid, root, meta, "r")
            self.assertEqual(list(root.iterdir()), [])
            verifier.side_effect = None
            tx.retrieve(valid, root, meta, "r")
            self.assertTrue((root / "measurement.json").exists())
            verifier.assert_called_with(report, "card")
