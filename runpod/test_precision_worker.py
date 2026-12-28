"""Offline checks for private CUDA staging, time bounds and report publication."""

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import precision_status as status
import precision_worker as worker


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PrecisionWorkerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.slot = self.root / "restore.tar"
        self.env = {
            "SPT_TASK": "benchmark",
            "SPT_BENCHMARK_PROFILE": "paired",
            "SPT_PRECISION_PAIR": "true",
            "SPT_GPU_ID": worker.ADA,
            "TF_ENABLE_ONEDNN_OPTS": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "SPT_COMMIT": "a" * 40,
            "SPT_EXPERIMENT": "12-1",
            "RUNPOD_POD_ID": "pod",
            "SPT_GLOBAL_VOLUME_ID": "global",
            "SPT_EXPIRY": "3600",
        }
        self.addCleanup(os.umask, os.umask(0o077))
        for p in (
            patch.dict(os.environ, self.env, clear=True),
            patch.object(worker, "WORKSPACE", self.root),
            patch.object(worker.time, "time", return_value=10),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_environment(self):
        self.assertEqual(worker.environment(), ("4090", 3360))
        with patch.dict(os.environ, SPT_GPU_ID=worker.MIG24):
            self.assertEqual(worker.environment(), ("blackwell", 3360))
        for key, bad in {
            "SPT_GPU_ID": "other",
            "SPT_PRECISION_PAIR": "false",
            "SPT_COMMIT": "wrong",
            "SPT_EXPERIMENT": "other",
            "SPT_EXPIRY": "4200",
            "TF_ENABLE_ONEDNN_OPTS": "1",
            "SPT_RESULT_TOKEN": "secret",
            "RUNPOD_API_KEY": "secret",
        }.items():
            with (
                self.subTest(key=key),
                patch.dict(os.environ, {key: bad}),
                self.assertRaises(ValueError),
            ):
                worker.environment()
        with patch.dict(os.environ, SPT_EXPIRY="249"), self.assertRaises(TimeoutError):
            worker.environment()

    def test_snapshot(self):
        root = self.root / worker.PREFIX
        (root / "musdb18").mkdir(parents=True)
        source = root / "musdb18/provenance.json"
        source.write_text("provenance")
        receipt = root / "snapshot.json"
        spec = {"kind": worker.PREFIX, "verified_audio_files": 50}
        raw = worker.encoded(spec)
        receipt.write_bytes(raw)
        with (
            patch.object(worker, "GLOBAL", self.root),
            patch.object(worker.os.path, "ismount", return_value=True) as mounted,
            patch.object(worker, "manifest", return_value=spec) as manifest,
            patch.object(worker, "VALIDATION_SNAPSHOT_SHA256", sha(raw)),
        ):
            self.assertEqual(worker.snapshot_hash(), sha(raw))
            manifest.assert_called_once_with("provenance", training=False)
            mounted.assert_called_once_with(self.root)
            receipt.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "reconstructed"):
                worker.snapshot_hash()
            receipt.write_bytes(raw)
            mounted.return_value = False
            with self.assertRaises(ValueError):
                worker.snapshot_hash()

    def test_snapshot_failures_never_open_the_upload(self):
        root = self.root / worker.PREFIX
        (root / "musdb18").mkdir(parents=True)
        source = root / "musdb18/provenance.json"
        receipt = root / "snapshot.json"
        spec = {"kind": worker.PREFIX, "verified_audio_files": 50}
        boot = {"precision_boot": "start-study"}

        def rejected(stage):
            with self.assertRaises((ValueError, OSError)):
                worker.run(self.root / "result")
            self.assertEqual(status.current(self.root, boot), stage)

        with (
            patch.dict(os.environ, SPT_RELAY_COMMITMENT="e" * 64),
            patch.object(worker, "GLOBAL", self.root),
            patch.object(worker.os.path, "ismount", return_value=False) as mounted,
            patch.object(worker, "manifest", return_value=spec) as manifest,
            patch.object(worker, "private_inputs") as private,
            patch.object(worker.subprocess, "run") as execute,
        ):
            rejected("snapshot")
            mounted.return_value = True
            rejected("snapshot-provenance")
            source.write_text("metadata")
            for wrong in ({"kind": "musdb18-training-v1"}, {"verified_audio_files": 500}):
                manifest.return_value = spec | wrong
                rejected("snapshot-manifest")
            manifest.return_value = spec
            rejected("snapshot-receipt")
            receipt.write_bytes(worker.encoded(spec))
            # Internally consistent but unpinned metadata must still fail.
            rejected("snapshot-digest")
            private.assert_not_called()
            execute.assert_not_called()

    def test_wait_capped_by_upload_and_lease(self):
        for deadline, limit in ((1000, 250), (100, 100)):
            with (
                patch.object(worker.time, "time", side_effect=[10, limit]),
                self.assertRaises(TimeoutError),
            ):
                worker.private_inputs(self.root, deadline)

    def test_split_and_verify(self):
        raw = b"12345678mp3"
        spec = {"bytes": len(raw), "sha256": sha(raw)}
        pins = {"source": {"audio_sha256": sha(b"mp3")}}
        with (
            patch.object(worker, "descriptor", return_value=spec),
            patch.object(worker, "frozen_manifest", return_value=pins),
            patch.object(worker, "SIZE", 8),
            patch.object(worker, "verify_reference") as verify,
        ):
            for bad in (raw[:-1], b"x" + raw[1:]):
                self.slot.write_bytes(bad)
                with self.assertRaises(ValueError):
                    worker.private_inputs(self.root, 100)
            self.slot.write_bytes(raw)
            frozen, audio = worker.private_inputs(self.root, 100)
            verify.assert_called_once_with(frozen)
            self.assertEqual((frozen.read_bytes(), audio.read_bytes()), (raw[:8], raw[8:]))
            self.assertFalse(self.slot.exists())
            self.slot.symlink_to(frozen)
            with self.assertRaises(ValueError):
                worker.private_inputs(self.root, 100)
            self.slot.unlink()
            self.slot.write_bytes(raw)
            pins["source"]["audio_sha256"] = "f" * 64
            with self.assertRaises(ValueError):
                worker.private_inputs(self.root, 100)

    def test_allowlisted_graph_only(self):
        commit = worker.frozen_manifest()["source"]["upstream_commit"]
        pins = {"commit": commit, "sha256": {k: sha(k.encode()) for k in worker.GRAPH_FILES}}
        prefix = f"https://raw.githubusercontent.com/deezer/spleeter/{commit}/spleeter/"
        with (
            patch.object(worker, "frozen_manifest", return_value=worker.frozen_manifest()),
            patch.object(worker.json, "loads", return_value=pins),
            patch.object(worker.urllib.request, "build_opener") as opener,
        ):
            fetch = opener.return_value.open
            fetch.side_effect = lambda url, timeout: io.BytesIO(url.removeprefix(prefix).encode())
            worker.graph_sources(self.root, 100)
            self.assertCountEqual(
                [c.args[0] for c in fetch.call_args_list], [prefix + k for k in worker.GRAPH_FILES]
            )
            self.assertEqual(
                (self.root / "spleeter/utils/tensor.py").read_bytes(), b"utils/tensor.py"
            )
            fetch.side_effect = lambda *a, **kw: io.BytesIO(b"bad")
            with self.assertRaises(ValueError):
                worker.graph_sources(self.root, 100)
            pins["sha256"]["audio_example.mp3"] = "bad"
            fetch.reset_mock()
            with self.assertRaises(ValueError):
                worker.graph_sources(self.root, 100)
            fetch.assert_not_called()

    def test_relay_only_becomes_ready_after_setup(self):
        boot = {"precision_boot": "start-study"}
        stages = []

        def observe(*args, **kwargs):
            stages.append(status.current(self.root, boot))

        def hardware(*args, progress):
            observe()
            progress("cuda-driver")
            return {}, "driver"

        def private_inputs(work, deadline):
            observe()
            raise TimeoutError("stop before the first private byte")

        with (
            patch.dict(os.environ, SPT_RELAY_COMMITMENT="e" * 64),
            patch.dict(
                sys.modules,
                {"study_cuda_precision": Mock(hardware=hardware), "compare_cuda_precision": Mock()},
            ),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(worker, "snapshot_hash", side_effect=observe),
            patch.object(worker, "graph_sources", side_effect=observe),
            patch.object(worker.subprocess, "run", side_effect=observe),
            patch.object(worker, "private_inputs", side_effect=private_inputs),
        ):
            with self.assertRaises(TimeoutError):
                worker.run(self.root / "result")
            self.assertEqual(
                stages, ["snapshot", "cuda", "policy-tests", "graph", "weights", "await-input"]
            )
            with (
                patch.object(worker, "graph_sources", side_effect=RuntimeError),
                self.assertRaises(RuntimeError),
            ):
                worker.run(self.root / "result")
            self.assertEqual(status.current(self.root, boot), "graph")
            self.assertEqual(stages.count("await-input"), 1)
            with (
                patch.object(worker.tempfile, "TemporaryDirectory", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                worker.run(self.root / "result")
            self.assertEqual(status.current(self.root, boot), "workspace")
            self.assertEqual(stages.count("await-input"), 1)

    def test_cuda_failure_cannot_open_upload(self):
        def reject(device, target, *, progress):
            progress("cuda-driver-exit")
            raise RuntimeError("untrusted diagnostic text")

        with (
            patch.dict(os.environ, SPT_RELAY_COMMITMENT="e" * 64),
            patch.dict(
                sys.modules,
                {"study_cuda_precision": Mock(hardware=reject), "compare_cuda_precision": Mock()},
            ),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(worker, "snapshot_hash"),
            patch.object(worker, "private_inputs") as private,
            patch.object(worker.subprocess, "run") as command,
            self.assertRaises(RuntimeError),
        ):
            worker.run(self.root / "result")
        private.assert_not_called()
        command.assert_not_called()
        self.assertEqual(
            status.current(self.root, {"precision_boot": "start-study"}), "cuda-driver-exit"
        )

    def test_private_cleanup_and_bound_report(self):
        hardware = Mock(return_value=({}, "driver"))
        validate = Mock()
        modules = {
            "study_cuda_precision": Mock(hardware=hardware),
            "compare_cuda_precision": Mock(validate=validate),
        }
        report = {"source_commit": self.env["SPT_COMMIT"], "runtime": {}, "driver": "driver"}

        def execute(cmd, **kwargs):
            self.assertTrue(kwargs["check"])
            self.assertEqual(kwargs["timeout"], 3350)
            if "--output" in cmd:
                self.assertEqual(cmd[-4:], ["--device", "cuda", "--target", "4090"])
                cmd[cmd.index("--output") + 1].write_text(json.dumps(report))

        output = self.root / "result.json"
        with (
            patch.dict(sys.modules, modules),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(worker, "snapshot_hash", return_value=worker.VALIDATION_SNAPSHOT_SHA256),
            patch.object(
                worker,
                "private_inputs",
                side_effect=lambda work, _: (work / "frozen", work / "audio"),
            ),
            patch.object(worker, "graph_sources"),
            patch.object(worker.subprocess, "run", side_effect=execute) as commands,
        ):
            worker.run(output)
            self.assertEqual(commands.call_count, 3)
            hardware.assert_called_once_with("cuda", "4090", progress=worker.step)
            validate.assert_called_once_with(json.loads(output.read_text()), worker.ADA)
            self.assertEqual(
                json.loads(output.read_text()),
                dict(
                    report,
                    experiment="12-1",
                    pod_id="pod",
                    global_volume_id="global",
                    snapshot_sha256=worker.VALIDATION_SNAPSHOT_SHA256,
                    transfer=worker.descriptor(),
                ),
            )
            self.assertEqual(list(self.root.iterdir()), [output])
            output.unlink()
            report["source_commit"] = "b" * 40
            with self.assertRaises(ValueError):
                worker.run(output)
            self.assertEqual(list(self.root.iterdir()), [])
