import gzip
import json
import unittest
from pathlib import Path

from native_drum_tail_result import audit

RESULTS = Path(__file__).resolve().parents[1] / "docs/results"


class NativeDrumTailTest(unittest.TestCase):
    def setUp(self):
        self.study = json.loads(
            (RESULTS / "native-drum-tail-20261209/amd-cpu-summary.json").read_bytes()
        )
        self.cli = json.loads(
            gzip.decompress((RESULTS / "drum-frames-20261209/cuda-cli.json.gz").read_bytes())
        )

    def recover(self):
        return audit(self.study, self.cli, self.study["source_commit"], "cpu")

    def test_complete_cpu_archive(self):
        scored = self.recover()
        self.assertEqual(scored["full"], scored["bounded"])
        row = scored["full"]["drum_block6_head"]
        self.assertEqual((row["passed"], row["fixed"], row["introduced"]), (19, 2590, 484))
        self.assertEqual(scored["full"]["drum_head"]["probes"]["bass_guard"]["failed"], 110)

    def test_inconsistent_paired_counts(self):
        self.study["summary"]["full"]["drum_head"]["introduced"] += 1
        with self.assertRaisesRegex(ValueError, "paired calibration counts"):
            self.recover()

    def test_inconsistent_bass_bands(self):
        self.study["summary"]["full"]["drum_head"]["probes"]["bass_guard"]["failed"] -= 1
        with self.assertRaisesRegex(ValueError, "probe partitions"):
            self.recover()
