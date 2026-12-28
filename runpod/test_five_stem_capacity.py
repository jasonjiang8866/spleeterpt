"""Advisory read-only inventory for the fixed five-stem CUDA calibration pair."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import five_stem_capacity as catalog
from gpu_profile import ADA, MIG24


def quote(gpu, price, *regions):
    return {"gpu": gpu, "price": price, "availability": "LOW", "available_regions": list(regions)}


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.ada = quote(ADA, 0.89, "US-PA-1")
        self.mig = quote(MIG24, 0.69, "EU-RO-1", "EUR-IS-2")

    def test_low_without_regions_never_counts_as_an_offer(self):
        other = quote("NVIDIA GeForce RTX 5090", 0.69, "EU-RO-1")
        for level, reason in (("LOW", "no-eligible-regions"), ("NONE", "no-capacity")):
            with self.subTest(level=level):
                ada = self.ada | {"availability": level, "available_regions": []}
                pair = catalog.precision_pair([self.mig, other, ada])
                self.assertFalse(pair["both_quoted_with_regions"])
                self.assertEqual(pair["targets"]["4090"]["status"], reason)
                self.assertEqual(pair["targets"]["4090"]["eligible_region_count"], 0)
                self.assertEqual(pair["targets"]["blackwell"]["eligible_region_count"], 2)

    def test_exact_caps_and_disjoint_regions(self):
        pair = catalog.precision_pair([self.mig, self.ada | {"price": 0.90}])
        self.assertTrue(pair["both_quoted_with_regions"])
        for target, change, reason in (
            (ADA, {"price": 0.91}, "above-cap"),
            (MIG24, {"price": 0.70}, "above-cap"),
            (MIG24, {"availability": "NONE"}, "inconsistent-availability"),
            (ADA, {"availability": "UNKNOWN"}, "inconsistent-availability"),
            (MIG24, {"available_regions": []}, "no-eligible-regions"),
            *((ADA, {"price": x}, "invalid-price") for x in (None, True, 0, "0.88", float("nan"))),
        ):
            with self.subTest(target=target, change=change):
                rows = [q | change if q["gpu"] == target else q for q in [self.ada, self.mig]]
                result = catalog.precision_pair(rows)
                self.assertFalse(result["both_quoted_with_regions"])
                label = "4090" if target == ADA else "blackwell"
                self.assertEqual(result["targets"][label]["status"], reason)

    def test_inventory_reuses_gets_and_the_filtered_rows(self):
        api = Mock()

        def get(path):
            self.assertIn("minCudaVersion=12.8", path)
            return {
                "price": {"secure": 0.69},
                "availability": "LOW",
                "dataCenters": [
                    {"id": "US-PA-1", "availability": "NONE"},
                    {"id": "not a region", "availability": "HIGH"},
                ],
            }

        api.call.side_effect = get
        with (
            patch.object(catalog, "identity"),
            patch.object(catalog, "Runpod", return_value=api),
            patch.object(catalog.ReadOnly, "pods", return_value=[]),
            patch.object(catalog, "Path"),
            redirect_stdout(io.StringIO()) as output,
        ):
            catalog.main()
        report = json.loads(output.getvalue())
        self.assertTrue(report["read_only"])
        self.assertEqual(len(report["quotes"]), 5)
        self.assertEqual(api.call.call_count, 5)
        self.assertFalse(report["precision_pair"]["both_quoted_with_regions"])
        self.assertTrue(all(not q["available_regions"] for q in report["quotes"]))
