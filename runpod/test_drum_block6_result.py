import gzip
import json
import unittest

from drum_block6_result import ROOT, audit


class Block6RecoveryTests(unittest.TestCase):
    def setUp(self):
        results = ROOT / "docs/results"
        self.record = json.loads((results / "drum-block6-20261210/intel-cpu.json").read_bytes())
        self.cli = json.loads(
            gzip.decompress((results / "drum-frames-20261209/cuda-cli.json.gz").read_bytes())
        )

    def recover(self):
        return audit(self.record, self.cli, self.record["source_commit"], device="cpu")

    def test_observed_cpu_boundaries(self):
        counts = self.recover()
        self.assertEqual(counts["fp64"]["bass"]["failed"], 105)
        self.assertTrue(all(self.record["norm_head_pcm_match"].values()))

    def test_stage_cannot_claim_an_inexact_tf_splice(self):
        stage = self.record["arms"]["tf_conv"]["stages"]["bass_regression"]["conv"]
        stage.update(changed=1, rms=1e-9, max_abs=1e-7)
        with self.assertRaisesRegex(ValueError, "exact TF restoration"):
            self.recover()

    def test_waveform_transitions_must_reconcile(self):
        self.record["arms"]["fp64"]["stems"]["drums"]["fixed"] += 1
        with self.assertRaisesRegex(ValueError, "paired waveform counts"):
            self.recover()
