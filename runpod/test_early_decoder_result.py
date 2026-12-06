import gzip
import json
import unittest
from pathlib import Path

from early_decoder_result import ARMS, audit

RESULTS = Path(__file__).resolve().parents[1] / "docs/results"


def read(path):
    with gzip.open(RESULTS / path, "rt") as source:
        return json.load(source)


class Tests(unittest.TestCase):
    def setUp(self):
        self.study = read("native-early-decoder-20261203/intel.json.gz")
        self.cli = read("cuda-multiwindow-20261129/cuda-cli.json.gz")

    def verify(self, device="cpu"):
        return audit(self.study, self.cli, device=device, commit=self.study["source_commit"])

    def test_archived_intel_calibration(self):
        summary = self.verify()
        expected = [(19, 3314), (19, 3045), (19, 3259), (20, 2821)]
        for mode in ("full", "bounded"):
            self.assertEqual(
                [(summary[mode][a]["passed"], summary[mode][a]["failed_samples"]) for a in ARMS],
                expected,
            )

    def test_reject_target_change_with_stale_contrast(self):
        mode = self.study["cases"]["music_multiwindow"]["modes"]["full"]
        ratios = mode["arms"]["block_1"]["stems"]["bass"]["target_signed_error_over_tolerance"]
        idx = next(i for i, v in enumerate(ratios) if abs(v) > 1)
        ratios[idx] = 0
        mode["arms"]["block_1"]["stems"]["bass"]["target_failed"] -= 1
        with self.assertRaisesRegex(ValueError, "paired threshold"):
            self.verify()

    def test_cuda_native_hash_and_counts_match_the_measured_cli(self):
        self.study["device"] = "cuda"
        for name, case in self.study["cases"].items():
            frozen = self.cli["calibration"][name]
            case["reference_sha256"] = frozen["reference_sha256"]
            for mode, data in case["modes"].items():
                for arm in data["arms"].values():
                    arm["pcm_sha256"] = dict(frozen["output_pcm_sha256"][mode])
                    for stem, row in arm["stems"].items():
                        n = frozen[mode][stem]["strict_failed_samples"]
                        row.update(failed=n, max_tolerance_ratio=2.0 if n else 0.0)
                        if stem == "bass":
                            count = 199 if name == "music_multiwindow" else 0
                            row.update(
                                target_failed=count,
                                target_signed_error_over_tolerance=[2.0] * count,
                            )
                for pair in data["contrasts"].values():
                    pair.update(dict.fromkeys(pair, 0))
        self.assertEqual(
            self.verify("cuda")["full"]["native"], {"passed": 23, "failed_samples": 270}
        )
        base = self.study["cases"]["music_multiwindow"]["modes"]["bounded"]["arms"]["native"]
        base["pcm_sha256"]["bass"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "baseline PCM"):
            self.verify("cuda")


class DrumScopeTests(unittest.TestCase):
    def setUp(self):
        self.study = read("drum-scope-20261207/amd-cpu.json.gz")
        self.cli = read("native-early-decoder-20261205/cuda-cli.json.gz")

    def verify(self):
        return audit(
            self.study, self.cli, device="cpu", commit=self.study["source_commit"], drum_scope=True
        )

    def test_real_cpu_drum_crossings(self):
        summary = self.verify()
        self.assertEqual(summary["full"], summary["bounded"])
        self.assertEqual(
            summary["full"]["non_drums"],
            {
                "passed": 19,
                "failed_samples": 3534,
                "drums_fixed_vs_native": 131,
                "drums_new_vs_native": 98,
            },
        )

    def test_reject_wrong_ratio_or_window_and_missing_coverage(self):
        sample = self.study["cases"]["music_original"]["modes"]["bounded"]
        trace = sample["drum_trace"]
        ratio = trace["signed_ratio"]["drums_only"]
        old = ratio[0]
        ratio[0] += 1
        with self.assertRaisesRegex(ValueError, "signed drum ratio"):
            self.verify()
        ratio[0] = old
        trace["last_window"][0] += 1
        with self.assertRaisesRegex(ValueError, "synthesis support"):
            self.verify()
        trace["last_window"][0] -= 1
        sample["arms"]["native"]["stems"]["drums"]["failed"] -= 1
        with self.assertRaisesRegex(ValueError, "failure coverage"):
            self.verify()
