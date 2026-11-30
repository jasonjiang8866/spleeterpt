import gzip
import json
import unittest

from bass_window_result import BASELINE, audit


def intel():
    with gzip.open(BASELINE.with_name("bass-window-intel.json.gz")) as stream:
        return json.load(stream)


class TestBassWindowAudit(unittest.TestCase):
    def test_archived_block_six(self):
        study = intel()
        result = audit(study)
        self.assertEqual(len(result["transitions"]), 10)
        sixth = result["transitions"]["tf_through_decoder_6"]
        self.assertEqual(sixth["targets_still_failing"], 0)
        self.assertEqual(sixth["targets_fixed"], 0)
        self.assertEqual(sixth["outside_targets_fixed"], 178)
        self.assertEqual(sixth["outside_targets_introduced"], 0)
        self.assertAlmostEqual(sixth["targets_peak_over_tolerance"], 0.46944555)

    def test_same_counts_can_hide_a_target_regression(self):
        study = intel()
        before = study["arms"]["native"]["bass"]
        after = study["arms"]["tf_through_decoder_1"]["bass"]
        ratios = "target_signed_error_over_tolerance"
        before[ratios][:2] = [-1.1, 1.0]
        after[ratios][:2] = [-1.0, 1.1]
        before["target_failed"] = after["target_failed"] = 1
        after["fixed_vs_previous"] += 1
        after["introduced_vs_previous"] += 1
        following = study["arms"]["tf_through_decoder_2"]["bass"]
        following["fixed_vs_previous"] += 1
        following["introduced_vs_previous"] += 1
        row = audit(study)["transitions"]["tf_through_decoder_1"]
        self.assertEqual(row["targets_fixed"], 1)
        self.assertEqual(row["targets_introduced"], 1)
        self.assertEqual(row["targets_still_failing"], 1)

    def test_incomplete_or_contradictory_evidence(self):
        for defect in (
            "missing cut",
            "wrong coordinates",
            "missing stem",
            "inconsistent churn",
            "short target vector",
            "nonfinite",
            "inexact positive control",
            "relabelled GPU",
        ):
            with self.subTest(defect=defect):
                study = intel()
                arms = study["arms"]
                ratios = "target_signed_error_over_tolerance"
                if defect == "missing cut":
                    del arms["tf_through_decoder_6"]
                elif defect == "wrong coordinates":
                    study["target_left_bass_samples"].reverse()
                elif defect == "missing stem":
                    del arms["tf_inverse"]["piano"]
                elif defect == "inconsistent churn":
                    arms["tf_inverse"]["bass"]["introduced_vs_previous"] = 0
                elif defect == "short target vector":
                    arms["native"]["bass"][ratios].pop()
                elif defect == "nonfinite":
                    arms["native"]["bass"][ratios][0] = float("nan")
                elif defect == "inexact positive control":
                    arms["official_target_window"]["bass"][ratios][0] = 0.25
                else:
                    study.update(device="cuda", matches_historical_cuda_baseline=True)
                with self.assertRaises(ValueError):
                    audit(study)
