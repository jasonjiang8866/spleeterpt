import gzip
import json
import unittest

from drum_block6_result import ROOT, audit
from gpu_profile import ADA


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

    def test_paired_cpu_record(self):
        self.record = json.loads(
            (ROOT / "docs/results/drum-block6-20261210/amd-cpu-paired.json").read_bytes()
        )
        self.assertEqual(self.recover()["tf_norm"]["bass"]["failed"], 181)
        self.assertEqual(self.record["probe_failure_patterns"]["bass_regression"], {"00000": 145})
        del self.record["probe_failure_patterns"]
        with self.assertRaisesRegex(ValueError, "groups missing"):
            self.recover()

    def test_ada_requires_device_and_current_reference_but_has_distinct_controls(self):
        # Synthetic CUDA identity over an existing paired fixture with different counts.
        record = json.loads(
            (ROOT / "docs/results/drum-block6-20261210/amd-cpu-paired.json").read_bytes()
        )
        reference = self.cli["calibration"][record["track"]]["reference_sha256"]
        record.update(device="cuda", gpu_name=ADA, reference_sha256=reference)
        args = record, self.cli, record["source_commit"]
        self.assertEqual(audit(*args, expected_gpu=ADA)["tf_norm"]["bass"]["failed"], 181)
        with self.assertRaisesRegex(ValueError, "identity"):
            audit(*args)
        record["reference_sha256"] = {}
        with self.assertRaisesRegex(ValueError, "identity"):
            audit(*args, expected_gpu=ADA)
        previous = ROOT / "docs/results/native-drum-tail-20261209/blackwell-summary.json"
        record.update(
            reference_sha256=reference, gpu_name=json.loads(previous.read_bytes())["gpu_name"]
        )
        with self.assertRaisesRegex(ValueError, "identity"):
            audit(*args, expected_gpu=ADA)
        with self.assertRaisesRegex(ValueError, "Blackwell waveform"):
            audit(*args)

    def test_stage_cannot_claim_an_inexact_tf_splice(self):
        stage = self.record["arms"]["tf_conv"]["stages"]["bass_regression"]["conv"]
        stage.update(changed=1, rms=1e-9, max_abs=1e-7)
        with self.assertRaisesRegex(ValueError, "exact TF restoration"):
            self.recover()

    def test_waveform_transitions_must_reconcile(self):
        self.record["arms"]["fp64"]["stems"]["drums"]["fixed"] += 1
        with self.assertRaisesRegex(ValueError, "paired waveform counts"):
            self.recover()


class PairedProbesTests(unittest.TestCase):
    def setUp(self):
        from drum_block6_result import ARMS, PAIRED_GROUPS, PROBES

        self.flags = {arm: {g: [False] * PROBES[g] for g in PAIRED_GROUPS} for arm in ARMS}
        for arm, positions in (
            ("fp64", (0, 1)),
            ("tf_conv", (1, 2)),
            ("tf_norm", (0,)),
            ("tf_head", (0,)),
        ):
            for i in positions:
                self.flags[arm]["bass_regression"][i] = True

    def test_equal_totals_retain_the_coordinate_swap(self):
        from drum_block6_result import audit_patterns, failure_patterns

        result = failure_patterns(self.flags)
        self.assertEqual(
            result["bass_regression"], {"00000": 142, "00100": 1, "01011": 1, "01100": 1}
        )
        arms = {
            a: {"probes": {g: {"failed": sum(bits)} for g, bits in groups.items()}}
            for a, groups in self.flags.items()
        }
        same = {"bass": True, "drums": True}
        audit_patterns(result, arms, same)
        result["bass_regression"]["00000"] -= 1
        result["bass_regression"]["00100"] += 1
        with self.assertRaisesRegex(ValueError, "marginal"):
            audit_patterns(result, arms, same)

    def test_missing_new_report_patterns_and_unequal_lengths(self):
        from drum_block6_result import audit_patterns, failure_patterns

        with self.assertRaisesRegex(ValueError, "groups missing"):
            audit_patterns({}, {}, {})
        self.flags["tf_conv"]["drum_target"].pop()
        with self.assertRaises(ValueError):
            failure_patterns(self.flags)
