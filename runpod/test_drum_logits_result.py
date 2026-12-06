import gzip
import json
import unittest
from pathlib import Path

from drum_logits_result import audit

ROOT = Path(__file__).resolve().parents[1] / "docs/results"


class TestDrumLogits(unittest.TestCase):
    def setUp(self):
        self.study = json.loads(
            gzip.decompress((ROOT / "drum-logits-20261207/amd-cpu.json.gz").read_bytes())
        )
        self.cli = json.loads(
            gzip.decompress((ROOT / "drum-scope-20261207/cuda-cli.json.gz").read_bytes())
        )

    def audit(self):
        return audit(self.study, self.cli, self.study["source_commit"], "cpu")

    def test_observed_cpu_replay(self):
        result = self.audit()
        self.assertTrue(self.study["historical_pcm_match"])
        self.assertEqual(result["tf_drums"]["target_failed"], 0)
        self.assertEqual(result["tf_drums"]["stem_failures"]["drums"], 903)

    def test_wrong_scope_and_inconsistent_waveform_are_rejected(self):
        sha = self.study["arms"]["tf_non_drums"]["left_frame_bins_vs_candidate"]["logits"]["drums"]
        original = sha["sha256"]
        sha["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Effective logits"):
            self.audit()
        sha["sha256"] = original
        self.study["arms"]["tf_drums"]["target_output"][0] += 1
        with self.assertRaisesRegex(ValueError, "signed target"):
            self.audit()
