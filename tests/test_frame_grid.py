"""Test the isolated operator edits, waveform support and all published cells."""

import gzip
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def grid(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("study_frame_grid")


def test_single_frame_boundary_and_unchanged_untargeted_tracks(grid):
    assert grid.guarded_interval("all") == (198657, 206848)
    assert grid.guarded_interval(200) == (200705, 204800)
    for bad in (True, 199.0, 197, 203, "198"):
        with pytest.raises(ValueError):
            grid.guarded_interval(bad)
    base = {s: torch.zeros(2, 206850) for s in grid.STEMS}
    for frame in range(198, 203):
        a, b = grid.guarded_interval(frame)
        out = {s: v.clone() for s, v in base.items()}
        out["piano"][0, [a, b - 1]] = 0.1
        grid.guard(base, out, frame)
        for loc in (a - 1, b):
            out["other"][1, loc] = -0.0
            with pytest.raises(ValueError, match="outside frame"):
                grid.guard(base, out, frame)
            out["other"][1, loc] = 0.0


@pytest.mark.parametrize("mode", ["D6", "head", "tail"])
def test_native_split_and_handle_cleanup(grid, monkeypatch, mode):
    class Layer(torch.nn.Module):
        def forward(self, wide=False):
            return wide

    nets = {
        s: SimpleNamespace(decoder=[Layer() for _ in range(6)], output=Layer()) for s in grid.STEMS
    }
    model = SimpleNamespace(unets=nets)

    def check(m, wave, **kwargs):
        assert kwargs == {"wide_fft": True}
        for s, net in m.unets.items():
            assert not any(layer() for layer in net.decoder[:-1])
            assert net.output() == (s in grid.PAIR and mode in ("head", "tail"))
            assert net.decoder[-1]() == (s in grid.PAIR and mode in ("D6", "tail"))
        raise RuntimeError("stop after hooks")

    monkeypatch.setattr(grid.audio, "separate", check)
    with pytest.raises(RuntimeError, match="after hooks"):
        grid.precision_run(model, None, grid.PAIR, mode)
    for n in nets.values():
        assert not n.output._forward_pre_hooks and not n.decoder[-1]._forward_pre_hooks


def test_reference_staging_does_not_mix_inputs(grid, tmp_path):
    x = np.zeros((5, 2, 5), dtype="float32")
    for profile in grid.PROFILES:
        np.save(tmp_path / f"{profile}-a.npy", x, allow_pickle=False)
        meta = {"a": {"input": "A", "tf": grid.fingerprints(dict(zip(grid.STEMS, x, strict=True)))}}
        (tmp_path / f"{profile}-references.json").write_text(json.dumps(meta))
    assert len(grid.refs_for(tmp_path, "a", "A")) == 2
    with pytest.raises(ValueError, match="Mismatched"):
        grid.refs_for(tmp_path, "a", "B")
    x[-1, 0, -1] = 1.0
    np.save(tmp_path / "default-a.npy", x, allow_pickle=False)
    with pytest.raises(ValueError, match="Mismatched"):
        grid.refs_for(tmp_path, "a", "A")


def test_pinned_source_matches_history(grid):
    root = Path(__file__).resolve().parents[1]
    spec, _ = grid.checked_manifest()
    original = json.loads(
        (root / "docs/results/five-stem-20261102/5stems-strict-final.json").read_bytes()
    )
    assert original["input"] == "audio_example.mp3"
    assert spec["source"]["audio_sha256"] == original["input_sha256"]
    assert spec["source"]["upstream_commit"] == original["upstream_commit"]


def check_row(grid, row, base):
    assert set(row["stems"]) == set(grid.STEMS)
    for stem, d in row["stems"].items():
        old = base["stems"][stem]
        for region in ("core", "support"):
            v = d[region]
            assert 0 <= v["failed_l"] <= v["failed"]
            assert v["failed"] == old[region]["failed"] - v["fixed"] + v["new"]
            assert 0 <= v["rms"] <= v["peak"]
            assert (v["peak"] > 1) == bool(v["failed"])
        assert (
            d["full_failed"] - d["support"]["failed"]
            == old["full_failed"] - old["support"]["failed"]
        )
    pair = row["pair_core"]
    overlap = sum(row["stems"][s]["core"]["failed"] for s in grid.PAIR)
    assert pair["failed"] + pair["both"] == overlap


def test_complete_archive(grid):
    data = json.loads(gzip.decompress((grid.ARCHIVE / "grid.json.gz").read_bytes()))
    assert data["input_kind"] == "frozen_stem_sum_proxy" and data["verified_mp3_sha256"] is None
    assert not data["release_eligible"] and not data["holdout_opened"]
    assert data["frames"] == [198, 202] and data["core"] == list(grid.CORE)
    assert data["support"] == list(grid.SUPPORT)
    assert data["stems"] == list(grid.STEMS)
    assert (data["atol"], data["rtol"]) == (grid.ATOL, grid.RTOL)
    assert data["frozen_sha256"] == grid.checked_manifest()[0]["sha256"]
    records = data["profiles"]
    assert set(records) == set(grid.PROFILES)
    expected = {
        "network",
        "decoder",
        "head",
        "D6_conv",
        "D6_elu",
        "D6_bn",
        "wide_D6",
        "wide_head",
        "wide_tail",
    }
    expected.update(f"{k}{i}" for k in ("D", "E") for i in range(1, 7))
    count = 0
    for profile, cases in records.items():
        assert set(cases) == set(grid.CASES)
        for name, case in cases.items():
            prior = grid.compare_previous(
                profile, name, case["input"], case["tf"][profile], case["native"]
            )
            assert case["baseline"][profile] == prior["baseline"]["local"]
            assert case["tf"] == records["avx2"][name]["tf"]
            assert set(case["tf"]) == set(grid.PROFILES)
            assert len(case["rows"]) == 126
            assert {(r["layer"], r["frame"]) for r in case["rows"]} == {
                (k, f) for k in expected for f in ("all", 198, 199, 200, 201, 202)
            }
            assert {(r["layer"], r["frame"]) for r in case["rows"] if r.get("direct_check")} == {
                ("network", "all"),
                ("wide_D6", 200),
            }
            for r in case["rows"]:
                assert set(r["changed_bins"]) == set(grid.PAIR)
                assert all(
                    0 <= v <= (10240 if r["frame"] == "all" else 2048)
                    for v in r["changed_bins"].values()
                )
                assert set(r["arms"]) == set(grid.ARMS)
                for arm, byref in r["arms"].items():
                    count += 1
                    assert set(byref) == set(grid.PROFILES)
                    for p, m in byref.items():
                        check_row(grid, m, case["baseline"][p])
                        if all(r["changed_bins"][s] == 0 for s in grid.ARMS[arm]):
                            assert m == case["baseline"][p]
            assert case["synthesis"] in {"local_checked", "full"}
            assert set(case["global"]) == set(grid.SUBSETS) | set(grid.EXTRA) | {
                f"{a}_{s}" for a in ("trio", "all") for s in ("D6", "head", "tail")
            }
            for entry in case["global"].values():
                assert set(entry["hashes"]) == set(grid.STEMS)
                assert set(entry["scores"]) == set(grid.PROFILES)
                for p, tracks in entry["scores"].items():
                    assert set(tracks) == set(grid.STEMS)
                    for stem, t in tracks.items():
                        row = t["full"]
                        before = case["baseline"][p]["stems"][stem]["full_failed"]
                        assert row["failed"] == before - row["fixed"] + row["new"]
                        if row["failed"] <= 24:
                            assert len(t["violations"]) == row["failed"]
    assert count == 1512


@pytest.mark.parametrize("length", [212500, 530000])
@torch.inference_mode()
def test_local_synthesis_against_full(grid, length):
    from dataclasses import replace

    from spleeterpt.model import Spleeter

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(22)
        model = Spleeter(replace(grid.CONFIG, filters=(1,) * 6)).eval()
        replay = grid.Replay(model, torch.randn(2, length) * 0.03)
        kernel = grid.LocalSynthesis(replay)
        for selected in grid.ARMS.values():
            edits = {s: torch.randn_like(replay.logits[s][:, :, grid.FRAMES]) for s in selected}
            expected = replay.render(grid.inject(replay.native, edits))
            actual = kernel.render(edits)
            assert grid.fingerprints(actual) == grid.fingerprints(expected)
        replay.check_identity(
            kernel.render({s: replay.logits[s][:, :, grid.FRAMES] for s in grid.PAIR})
        )
        with pytest.raises(ValueError):
            kernel.render({"drums": torch.ones(1, 2, 1, 1024)})
        with pytest.raises(ValueError):
            kernel.render({"bass": torch.full_like(edits["bass"], float("nan"))})


def test_head_subsets_are_exhaustive_and_hooks_isolated(grid, monkeypatch):
    from itertools import combinations

    assert set(grid.SUBSETS.values()) == {
        c for n in (1, 2) for c in combinations(("drums", "bass", "piano"), n)
    }
    nets = {
        s: SimpleNamespace(decoder=[torch.nn.Identity()], output=torch.nn.Identity())
        for s in grid.STEMS
    }
    model = SimpleNamespace(unets=nets)
    observed = []

    def capture(m, wave, wide_fft):
        assert wide_fft
        pair = []
        for part in ("decoder", "output"):
            hit = set()
            for name, net in m.unets.items():
                layer = net.output if part == "output" else net.decoder[-1]
                if layer._forward_pre_hooks:
                    hit.add(name)
            pair.append(hit)
        observed.append(pair)

    monkeypatch.setattr(grid.audio, "separate", capture)
    for heads in grid.SUBSETS.values():
        grid.split_precision(model, None, grid.TRIO, heads)
        assert observed[-1] == [set(grid.TRIO), set(heads)]
        assert all(
            not n.output._forward_pre_hooks and not n.decoder[-1]._forward_pre_hooks
            for n in nets.values()
        )
    with pytest.raises(ValueError):
        grid.split_precision(model, None, ("noise",), ())


def test_interactive_report_contains_exact_archive(grid):
    import base64

    page = (grid.ARCHIVE / "spleeterpt-frame-grid-198-202.html").read_text(encoding="utf-8")
    token = page.split('<script type="application/octet-stream" id="data">')[1].split("</script>")[
        0
    ]
    decoded = json.loads(gzip.decompress(base64.b64decode(token, validate=True)))
    assert (
        decoded.pop("previous") == json.loads((grid.ARCHIVE / "cross.json").read_bytes())["cases"]
    )
    assert decoded == json.loads(gzip.decompress((grid.ARCHIVE / "grid.json.gz").read_bytes()))
    assert "connect-src 'none'" in page


def test_remaining_stems_complete_the_two_by_two(grid, monkeypatch):
    assert grid.SUBSETS["D6_p"] == ("piano",)
    calls = []

    def stub(model, wave, d6, heads):
        assert len(set(d6)) == len(d6) and set(grid.TRIO) <= set(d6)
        assert heads == ("piano",)
        calls.append(frozenset(d6) - set(grid.TRIO))
        return {}

    monkeypatch.setattr(grid, "split_precision", stub)
    monkeypatch.setattr(grid, "record_control", lambda *args: None)
    grid.remaining_stems(None, None, {})
    assert len(calls) == 3
    assert set(calls) == {
        frozenset(["vocals"]),
        frozenset(["other"]),
        frozenset(["vocals", "other"]),
    }


def test_encoded_and_decoded_gates_on_impulse_mp3(grid, tmp_path):
    import hashlib

    import soundfile as sf

    pytest.importorskip("tensorflow")
    if "MP3" not in sf.available_formats():
        pytest.skip("MP3 codec unavailable")
    path = tmp_path / "impulse.mp3"
    transient = np.zeros((8704, 2), dtype=np.float32)
    transient[510, :] = (0.35, -0.25)
    sf.write(path, transient, 44100, format="MP3")
    x = grid.audio.read_audio(path, grid.CONFIG.sample_rate)
    length = grid.CONFIG.hop_length * grid.CONFIG.segment_frames * 2 + 137
    repeated = x.repeat(1, (length + x.shape[1] - 1) // x.shape[1])[:, :length]
    spec = {
        "source": {"audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        "cases": {
            name: {"samples": v.shape[1], "input_pcm_sha256": grid.pcm_hash(v.numpy())}
            for name, v in zip(grid.CASES, (x, repeated), strict=True)
        },
    }
    checked = grid.prepare(path, spec, {})
    assert torch.equal(checked[grid.CASES[0]], x)
    assert torch.equal(checked[grid.CASES[1]], repeated)
    spec["cases"][grid.CASES[1]]["input_pcm_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="calibration mode"):
        grid.prepare(path, spec, {})
    path.write_bytes(path.read_bytes() + b"extra")
    with pytest.raises(ValueError, match="before decoding"):
        grid.prepare(path, spec, {})


def test_replay_covers_every_candidate_stem_and_edge(grid):
    verify = importlib.import_module("verify_frame_candidates")
    archive = json.loads(gzip.decompress((grid.ARCHIVE / "grid.json.gz").read_bytes()))
    checks = json.loads((grid.ARCHIVE / "candidate-replay.json").read_bytes())
    spec, _ = grid.checked_manifest()
    assert not checks["release_eligible"] and not checks["holdout_opened"]
    assert set(verify.CANDIDATES) == {"D6_p_vocals", "D6_p_all"}
    assert set(checks["profiles"]) == set(grid.PROFILES)
    for profile, cases in checks["profiles"].items():
        assert set(cases) == {*grid.CASES, "silence", "boundary_impulses"}
        for name, case in cases.items():
            assert set(case["policies"]) == set(verify.CANDIDATES)
            for key, rec in case["policies"].items():
                assert set(rec["hashes"]) == set(grid.STEMS)
                if name in grid.CASES:
                    prior = archive["profiles"][profile][name]
                    assert case["input"] == prior["input"] and case["kind"] == "proxy"
                    assert rec["matches_grid"] and rec["hashes"] == prior["global"][key]["hashes"]
                    for by_stem in prior["global"][key]["scores"].values():
                        assert all(t["full"]["failed"] == 0 for t in by_stem.values())
                else:
                    assert case["input"] == spec["cases"][name]["input_pcm_sha256"]
                    assert case["kind"] == "frozen_edge"
                    assert set(rec["vs_frozen"]) == set(grid.STEMS)
                    for row in rec["vs_frozen"].values():
                        assert (row["failed"] > 0) == (row["peak"] > 1)
