import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from five_stem_recovery import verify
from gpu_profile import MIG24
from test_five_stem_result import fixture


def prepare(root):
    result = fixture()
    raw = json.dumps(result["report"]).encode()
    archive = root / "listening-and-metrics.tar"
    with tarfile.open(archive, "w") as tar:
        info = tarfile.TarInfo("report.json")
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
    result["report"]["bundle"] = {
        "bytes": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "files": {"report.json": {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}},
    }
    (root / "result.json").write_text(json.dumps(result))
    (root / "provision.json").write_text(
        json.dumps(
            {
                "cleanup_confirmed": True,
                "benchmark_profile": "five-stem",
                "commit": "a" * 40,
                "global_volume_id": "global1",
                "pod_id": "pod1",
                "gpu_id": MIG24,
            }
        )
    )


class Tests(unittest.TestCase):
    def test_reopens_export_without_compute(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepare(root)
            verify(root)
            self.assertTrue(
                json.loads((root / "recovery.json").read_text())["all_members_verified"]
            )

    def test_rejected_metrics_can_be_recovered_but_not_accepted(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepare(root)
            result = json.loads((root / "result.json").read_text())
            result["status"] = "failed"
            (root / "result.json").write_text(json.dumps(result))
            with self.assertRaises(ValueError):
                verify(root)
            verify(root, allow_rejected=True)
            recovery = json.loads((root / "recovery.json").read_text())
            self.assertTrue(recovery["all_members_verified"])
            self.assertFalse(recovery["gpu_acceptance_revalidated"])
            self.assertEqual(recovery["acceptance_status"], "rejected")
            result["report"]["commit"] = "b" * 40
            (root / "result.json").write_text(json.dumps(result))
            with self.assertRaises(ValueError):
                verify(root, allow_rejected=True)

    def test_requested_bass_window_cannot_be_lost_from_completed_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepare(root)
            path = root / "provision.json"
            meta = json.loads(path.read_text())
            meta.update(cli_acceptance=True, cuda_cli_profile="fft64", cuda_bass_study=True)
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "omitted the requested bass"):
                verify(root, allow_rejected=True)

    def test_requested_early_decoder_must_be_present_when_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepare(root)
            path = root / "provision.json"
            meta = json.loads(path.read_text())
            meta.update(cli_acceptance=True, cuda_cli_profile="fft64", cuda_early_decoder=True)
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "omitted native decoder"):
                verify(root, allow_rejected=True)

    def test_rejects_missing_cleanup_or_corruption(self):
        for corrupt in (False, True):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                prepare(root)
                if corrupt:
                    (root / "listening-and-metrics.tar").write_bytes(b"broken")
                else:
                    meta = json.loads((root / "provision.json").read_text())
                    meta["cleanup_confirmed"] = False
                    (root / "provision.json").write_text(json.dumps(meta))
                with self.assertRaises((ValueError, RuntimeError)):
                    verify(root)
                self.assertFalse((root / "recovery.json").exists())


if __name__ == "__main__":
    unittest.main()
