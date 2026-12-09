import gzip
import json
import unittest

from drum_frames_result import ROOT, audit


class DrumFrameTrace(unittest.TestCase):
    def setUp(self):
        results = ROOT / "docs/results"
        self.study = json.loads(
            gzip.decompress((results / "drum-frames-20261209/amd-cpu.json.gz").read_bytes())
        )
        self.cli = json.loads(
            gzip.decompress((results / "drum-logits-20261207/cuda-cli.json.gz").read_bytes())
        )

    def verify(self):
        return audit(self.study, self.cli, self.study["source_commit"], "cpu")

    def test_replayed_controls_and_counts(self):
        self.assertTrue(self.study["historical_pcm_match"])
        rows = self.verify()["arms"]
        self.assertEqual([r["failed"]["bass"] for r in rows.values()], [419, 364, 419, 364])

    def test_trace_cannot_drop_a_coordinate_or_relabel_frames(self):
        self.study["trace"]["bass"]["sample"].pop()
        with self.assertRaises(ValueError):
            self.verify()
        self.setUp()
        self.study["arms"]["four_frames"]["target_output"][0] += 0.00001
        with self.assertRaisesRegex(ValueError, "target partition"):
            self.verify()
