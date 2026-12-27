"""Audit the original-input grid and two independent CPU follow-ups without raw audio."""

import gzip
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/results/frame-original-20261227"


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("verify_original_candidates")


@pytest.fixture(scope="module")
def reports():
    grid = json.loads(gzip.decompress((OUT / "grid.json.gz").read_bytes()))
    return (
        grid,
        json.loads((OUT / "replay.json").read_bytes()),
        json.loads((OUT / "guards.json").read_bytes()),
    )


def test_stereo_difference_both_directions(runner):
    z = np.zeros((2, 4), dtype=np.float32)
    a, b = z.copy(), z.copy()
    a[0, 3] = 2e-5
    b[1, 3] = -2e-5
    row = runner.measure(a, b, z)
    assert row["fixed"] == row["new"] == row["failed"] == 1
    assert row["failed_l"] == 0
    assert row["worst"] == [1, 3] and row["violations"] == [[1, 3]]
    assert row["peak"] == pytest.approx(2)
    with pytest.raises(ValueError):
        runner.measure(a, b[:, :-1], z)
    b[1, 3] = np.nan
    with pytest.raises(ValueError):
        runner.measure(a, b, z)


def test_calibration_identities_and_full_replay(runner, reports):
    grid, replay, _ = reports
    spec, _ = runner.checked_manifest()
    assert runner.cross_check(grid, replay, spec) == 80
    assert grid["frames"] == [198, 202] and grid["stems"] == list(runner.STEMS)
    assert grid["core"] == [201728, 203776] and grid["support"] == [198657, 206848]
    for run in replay["profiles"].values():
        for name, c in run["cases"].items():
            for policy in c["policies"].values():
                for ref in ("local", "frozen"):
                    assert set(policy[ref]) == set(policy["hashes"]) == set(runner.STEMS)
                    for stem, r in policy[ref].items():
                        base = c["policies"]["native"][ref][stem]
                        assert r["failed"] == base["failed"] - r["fixed"] + r["new"]
                        assert (r["peak"] > 1) == bool(r["failed"])
                        if r["failed"]:
                            ch, i = r["worst"]
                            assert ch in (0, 1) and 0 <= i < spec["cases"][name]["samples"]
                            if r["failed"] <= 24:
                                assert r["worst"] in r["violations"]
                                assert len(r["violations"]) == r["failed"]
                        if name == "silence":
                            assert r["peak"] == 0


@pytest.mark.parametrize("field", ["input_kind", "tf", "prediction", "score", "short"])
def test_cross_check_rejects_drift(runner, reports, monkeypatch, field):
    grid, replay, _ = reports
    spec, _ = runner.checked_manifest()
    cell = grid["profiles"]["avx2"]["music_original"]
    policy = cell["global"]["D6_p_all"]
    target, key = {
        "input_kind": (grid, "input_kind"),
        "tf": (cell["tf"]["frozen"], "bass"),
        "prediction": (policy["hashes"], "drums"),
        "score": (policy["scores"]["frozen"]["other"]["full"], "peak"),
        "short": (replay["profiles"]["default"]["cases"]["music_short"], "input"),
    }[field]
    monkeypatch.setitem(target, key, "changed")
    with pytest.raises(ValueError):
        runner.cross_check(grid, replay, spec)


def test_original_grid_coverage_and_exterior(runner, reports):
    grid, _, _ = reports
    sources = {
        "network",
        "decoder",
        "head",
        "wide_D6",
        "wide_head",
        "wide_tail",
        "D6_conv",
        "D6_elu",
        "D6_bn",
    }
    sources.update(f"{k}{i}" for k in ("D", "E") for i in range(1, 7))
    cells = 0
    for cases in grid["profiles"].values():
        for c in cases.values():
            assert len(c["global"]) == 15 and len(c["rows"]) == 126
            assert {(r["layer"], r["frame"]) for r in c["rows"]} == {
                (k, f) for k in sources for f in ("all", *range(198, 203))
            }
            assert {(r["layer"], r["frame"]) for r in c["rows"] if r.get("direct_check")} == {
                ("network", "all"),
                ("wide_D6", 200),
            }
            for r in c["rows"]:
                assert set(r["arms"]) == {"drums", "bass", "both"}
                for arm, scores in r["arms"].items():
                    cells += 1
                    assert set(scores) == {"frozen", *runner.PROFILES}
                    for ref, obs in scores.items():
                        assert set(obs["stems"]) == set(runner.STEMS)
                        baseline = c["baseline"][ref]
                        for stem, row in obs["stems"].items():
                            b = baseline["stems"][stem]
                            assert c["baseline_full"][ref][stem]["failed"] == b["full_failed"]
                            for region in ("core", "support"):
                                stat = row[region]
                                assert (
                                    stat["failed"]
                                    == b[region]["failed"] - stat["fixed"] + stat["new"]
                                )
                                assert (stat["peak"] > 1) == bool(stat["failed"])
                            assert row["full_failed"] - row["support"]["failed"] == (
                                b["full_failed"] - b["support"]["failed"]
                            )
                        pair = obs["pair_core"]
                        assert pair["failed"] + pair["both"] == sum(
                            obs["stems"][s]["core"]["failed"] for s in ("drums", "bass")
                        )
                        if not r["changed_bins"].get(arm, sum(r["changed_bins"].values())):
                            assert obs == baseline
    assert cells == 1512


def test_guards_and_whole_clip_controls(runner, reports):
    grid, replay, guards = reports
    study = importlib.import_module("study_original_guards")
    assert guards["exploratory"] and not guards["release_eligible"] and not guards["holdout_opened"]
    assert guards["left_samples_zero_based"] == list(study.LEFT_SAMPLES)
    assert guards["windows_half_open"] == {k: list(v) for k, v in study.WINDOWS.items()}
    for key in (
        "converted_sha256",
        "verified_mp3_sha256",
        "frozen_sha256",
        "upstream_commit",
        "atol",
        "rtol",
    ):
        assert guards[key] == grid[key]
    assert set(guards["profiles"]) == set(runner.PROFILES)
    matches = 0
    for p, record in guards["profiles"].items():
        assert set(record["cases"]) == set(runner.CASES)
        for name, case in record["cases"].items():
            origin = replay["profiles"][p]["cases"][name]
            assert all(case[k] == origin[k] for k in ("input", "frozen", "samples"))
            assert set(case["policies"]) == set(study.POLICIES)
            for key, row in case["policies"].items():
                assert set(row["hashes"]) == set(row["frozen"]) == set(runner.STEMS)
                if key in runner.POLICIES:
                    assert row["hashes"] == origin["policies"][key]["hashes"]
                    matches += len(row["hashes"])
                for s, score in row["frozen"].items():
                    base = case["policies"]["native"]["frozen"][s]
                    for k in ("full", *study.WINDOWS):
                        if k == "piano" and name == "music_original":
                            assert "piano" not in score and "ratios_l" not in score
                            continue
                        r = score[k]
                        assert r["failed"] == base[k]["failed"] - r["fixed"] + r["new"]
                        assert 0 <= r["peak"] <= score["full"]["peak"]
                    if key in runner.POLICIES:
                        other = origin["policies"][key]["frozen"][s]
                        assert all(v == other[k] for k, v in score["full"].items())
                    if name == "music_multiwindow":
                        assert set(score["ratios_l"]) == {"533639", "769895"}
                        assert max(score["ratios_l"].values()) <= score["full"]["peak"]
    assert matches == 80


def test_output_head_factorial_and_independent_anchors(runner, reports):
    _, replay, _ = reports
    heads = json.loads((OUT / "heads.json").read_bytes())
    assert heads["exploratory"] and not heads["holdout_opened"] and not heads["release_eligible"]
    assert heads["baseline"] == "D6_p_all" and heads["wide_d6"] == list(runner.STEMS)
    assert heads["wide_output"] == {
        "D6_p_all": ["piano"],
        "add_drums": ["piano", "drums"],
        "add_bass": ["piano", "bass"],
        "add_both": ["piano", "drums", "bass"],
        "all_tail": list(runner.STEMS),
    }
    for key in (
        "converted_sha256",
        "verified_mp3_sha256",
        "frozen_sha256",
        "upstream_commit",
        "atol",
        "rtol",
    ):
        assert heads[key] == replay[key]
    assert set(heads["profiles"]) == set(runner.PROFILES)
    matches = 0
    for p, record in heads["profiles"].items():
        earlier = replay["profiles"][p]
        assert record["versions"] == earlier["versions"]
        assert set(record["cases"]) == set(earlier["cases"])
        for name, case in record["cases"].items():
            original = earlier["cases"][name]
            assert all(case[k] == original[k] for k in ("input", "samples", "frozen", "local"))
            policies = case["policies"]
            assert set(policies) == set(heads["wide_output"])
            for k, row in policies.items():
                assert set(row["hashes"]) == set(runner.STEMS)
                if k in ("D6_p_all", "all_tail"):
                    assert row["hashes"] == original["policies"][k]["hashes"]
                    matches += len(row["hashes"])
                for ref in ("frozen", "local"):
                    assert set(row[ref]) == set(runner.STEMS)
                    for stem, t in row[ref].items():
                        base = policies["D6_p_all"][ref][stem]
                        assert t["failed"] == base["failed"] - t["fixed"] + t["new"]
                        assert (t["peak"] > 1) == bool(t["failed"])
                        if k in original["policies"]:
                            anchor = original["policies"][k][ref][stem]
                            assert all(
                                t[field] == anchor[field]
                                for field in ("failed", "failed_l", "peak", "rms")
                            )
                        if name in runner.CASES and stem == "drums":
                            expected = (
                                {"291384", "291388"} if name == "music_original" else {"684081"}
                            )
                            assert set(t["left_ratios"]) == expected
                            for i, ratio in t["left_ratios"].items():
                                assert 0 <= ratio <= t["peak"]
                                if t["failed"] <= 24:
                                    assert (ratio > 1) == ([0, int(i)] in t.get("violations", []))
    assert matches == 100


def test_historical_coordinates_use_same_baseline(runner, reports):
    grid, _, _ = reports
    history = json.loads((OUT / "overlap.json").read_bytes())
    old = json.loads((ROOT / "docs/results/frame-logits-20261227/gpu-bounds.json").read_bytes())
    assert history["new_cuda_run"] is False and history["exploratory"]
    assert not history["release_eligible"] and not history["holdout_opened"]
    assert history["frozen_sha256"] == old["frozen_sha256"] == grid["frozen_sha256"]
    assert history["core"] == grid["core"]
    assert set(history["profiles"]) == set(runner.PROFILES)
    for p, profile in history["profiles"].items():
        assert profile["archived_commit"] == old["commit"]
        assert set(profile["cases"]) == set(runner.CASES)
        for name, case in profile["cases"].items():
            cell = grid["profiles"][p][name]
            assert case["native"] == cell["native"] and case["input"] == cell["input"]
            base = cell["baseline"]["frozen"]
            for key in ("drums", "bass", "either"):
                a = case["core"][key]
                assert a["cpu"] == (
                    base["pair_core"]["failed"]
                    if key == "either"
                    else base["stems"][key]["core"]["failed"]
                )
                assert a["stable_4090_only"] == sum(
                    old["stable_4090_only"][name]["core"][key + "_lr"]
                )
                assert (
                    min(a.values()) >= 0 and a["both"] + a["stable_only"] == a["stable_4090_only"]
                )
                assert a["both"] + a["cpu_only"] == a["cpu"]
            sites = case["historical_left_drum_ratios"]
            assert (
                sites == history["profiles"]["avx2"]["cases"][name]["historical_left_drum_ratios"]
            )
            assert set(sites) == {"4090", "blackwell"}
            for modes in sites.values():
                assert set(modes) == {"full", "bounded"}
                for ref in modes.values():
                    assert set(ref) == {"local", "frozen"}
                    for ratios in ref.values():
                        expected = {"291384", "291388"} if name == "music_original" else {"684081"}
                        assert set(ratios) == expected
                        assert all(np.isfinite(x) and x >= 0 for x in ratios.values())
