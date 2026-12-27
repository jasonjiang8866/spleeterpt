"""CPU-only controls, no TF, original recording or trained weights."""

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from spleeterpt.model import Spleeter


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("study_frame_logits")


@pytest.mark.parametrize("arm", ("drums", "bass", "both"))
def test_logit_scope(study, arm):
    source = torch.zeros(1, 5, 2, 512, 8)
    selected = study.ARMS[arm]
    value = torch.ones(1, 2, 5, 8)
    new = study.inject(source, {s: value for s in selected})
    assert not source.any()
    for i, stem in enumerate(study.STEMS):
        assert torch.all(new[:, i, :, 198:203] == int(stem in selected))
    assert not new[..., :198, :].any()
    assert not new[..., 203:, :].any()
    assert torch.count_nonzero(new) == len(selected) * 80


def test_reject_implicit_broadcast_nonfinite_and_unrequested_stem(study):
    x = torch.zeros(1, 5, 2, 512, 8)
    for name, donor in (
        ("piano", torch.ones(1, 2, 5, 8)),
        ("bass", torch.ones(1, 2, 1, 8)),
        ("bass", torch.full((1, 2, 5, 8), float("nan"))),
        ("drums", torch.ones(1, 2, 5, 8, dtype=torch.float64)),
    ):
        with pytest.raises(ValueError):
            study.inject(x, {name: donor})


def silent(study, n=326000):
    return {s: np.zeros((2, n), dtype=np.float32) for s in study.STEMS}


def test_cross_stem_migration_and_guard(study):
    ref, before, after = (silent(study, 771000) for _ in range(3))
    a, b = study.CORE
    before["drums"][0, a : a + 2] = 1
    before["bass"][0, a] = 1
    before["piano"][1, 770000] = after["piano"][1, 770000] = 1
    after["bass"][0, a + 1] = 1
    after["other"][1, b] = 1
    after["vocals"][1, b - 1] = 1
    score = study.Score(before, ref)
    r = score.evaluate(after)
    assert score.guards["piano"]["piano"] == 1
    assert r["stems"]["drums"]["core"]["fixed"] == 2
    assert r["stems"]["bass"]["core"]["new"] == 1
    assert r["stems"]["other"]["core"]["new"] == 0
    assert r["stems"]["other"]["support"]["new"] == 1
    assert r["stems"]["vocals"]["core"]["new"] == 1
    assert r["stems"]["piano"]["full_failed"] == 1
    assert r["pair_core"] == {"failed": 1, "fixed": 1, "new": 0, "both": 0}
    after["piano"][1, 770000] = 0
    with pytest.raises(ValueError, match="outside synthesis support"):
        score.evaluate(after)


def test_reject_unaligned_or_nonfinite_or_missing_audio(study):
    base = silent(study)
    score = study.Score(base, base)
    for value in (np.zeros((2, 325999), np.float32), np.full((2, 326000), np.inf, np.float32)):
        with pytest.raises(ValueError):
            score.evaluate({**base, "piano": value})
    with pytest.raises(ValueError):
        score.evaluate({"bass": base["bass"]})


def test_support_half_open_and_strict_limit(study):
    bounds = importlib.import_module("study_frame_bounds")
    assert bounds.CORE == (201728, 203776)
    assert bounds.SUPPORT == (198657, 206848)
    mask = np.zeros((2, 300000), dtype=bool)
    mask[0, [198656, 198657, 201728, 203776, 206847, 206848]] = True
    row = bounds.counts(mask)
    assert row == {"failed": 6, "reachable": 4, "core": 1, "outside": 2}
    assert bounds.ceiling([row, bounds.counts(mask[:, :10])])["pass_ceiling"] == 1
    err = np.array([[-1, 1], [1.0000001, -1.1]])
    assert study.stats(err, err)["failed"] == 2


@torch.inference_mode()
def test_real_native_path_and_five_track_coupling(study):
    # Full FFT and mask path, with tiny randomly initialized networks.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        net = Spleeter(replace(study.CONFIG, filters=(1,) * 6)).eval()
        wave = torch.randn((2, 215000)) * 0.01
        run = study.Replay(net, wave)
        delta = run.logits["drums"][:, :, 198:203] + 0.2
        result = run.render(study.inject(run.native, {"drums": delta}))
        row = study.Score(run.base, run.base).evaluate(result)
        for stem in study.STEMS:
            assert row["stems"][stem]["max_waveform_change"] > 0
        assert not net._forward_pre_hooks
        assert not any(net._forward_hooks for net in net.unets.values())


def test_single_frame_keeps_every_other_bin(study):
    baseline = torch.zeros((1, 2, 512, 4))
    donor = torch.ones((1, 2, 5, 4))
    partials = dict(study.single_frames(baseline, donor))
    assert list(partials) == ["F198", "F199", "F200", "F201", "F202"]
    assert torch.equal(sum(partials.values()), donor)
    for i, value in enumerate(partials.values()):
        assert torch.all(value[:, :, i] == 1)
        assert torch.count_nonzero(value) == 8


def test_frozen_and_proxy_modes_cannot_be_confused(study, monkeypatch, tmp_path):
    import hashlib

    pytest.importorskip("tensorflow")
    import verify_audio_parity as parity

    mix = torch.zeros((2, 1000))
    cases = {n: mix for n in study.CASES}
    tracks = {s: mix.numpy() for s in study.STEMS}
    spec = {
        "cases": {
            n: {"samples": 1000, "input_pcm_sha256": study.pcm_hash(mix.numpy())} for n in cases
        }
    }
    monkeypatch.setattr(parity, "audio_cases", lambda *args: cases)
    monkeypatch.setattr(study.audio, "read_audio", lambda *args: mix)
    with pytest.raises(ValueError, match="calibration mode"):
        study.prepare(None, spec, {study.CASES[0]: tracks})
    source = tmp_path / "fixture.bin"
    raw = b"test-only bytes"
    spec["source"] = {"audio_sha256": hashlib.sha256(raw).hexdigest()}
    source.write_bytes(raw + b"!")
    with pytest.raises(ValueError, match="before decoding"):
        study.prepare(source, spec, {})
    source.write_bytes(raw)
    assert list(study.prepare(source, spec, {})) == list(study.CASES)
    spec["cases"][study.CASES[1]]["input_pcm_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="calibration mode"):
        study.prepare(source, spec, {})


def test_public_data_and_offline_view(study):
    import gzip
    import json

    folder = Path(__file__).resolve().parents[1] / "docs/results/frame-logits-20261227"
    page = (folder / "spleeterpt-frames-198-202.html").read_text(encoding="utf-8")
    data = json.loads(
        page.split('<script id="payload" type="application/json">')[1].split("</script>")[0]
    )
    r = json.loads(gzip.decompress((folder / "proxy.json.gz").read_bytes()))
    bounds = json.loads((folder / "gpu-bounds.json").read_bytes())
    default = json.loads(gzip.decompress((folder / "default.json.gz").read_bytes()))
    cross = json.loads((folder / "cross.json").read_text())
    assert data == {"study": r, "history": bounds, "default": default, "cross": cross}
    for case in study.CASES:
        for profile, record in (("avx2", r), ("default", default)):
            controls = record["cases"][case]
            pairs = cross["cases"][case][profile]
            assert set(pairs) == {"native", "both", "trio", "all"}
            for name, row in pairs.items():
                assert set(row) == {"avx2", "default"}
                for s in study.STEMS:
                    full = (
                        controls["baseline"]["local"]["stems"][s]["full_failed"]
                        if name == "native"
                        else controls["wide_all_frames"][name]["local"][s]["full"]["failed"]
                    )
                    assert row[profile][s]["failed"] == full
    assert r["environment"]["ONEDNN_MAX_CPU_ISA"] == "AVX2"
    assert default["environment"]["ONEDNN_MAX_CPU_ISA"] is None
    for name in study.CASES:
        assert r["cases"][name]["input_sha256"] == default["cases"][name]["input_sha256"]
        for key in ("local_tf_sha256", "native_sha256"):
            assert r["cases"][name][key] != default["cases"][name][key]
    for result in (r, default):
        check_counts(study, result, bounds)


def check_counts(study, r, bounds):
    assert r["input_kind"] == "frozen_stem_sum_proxy"
    assert not r["release_eligible"] and not r["holdout_opened"]
    spec, _ = study.checked_manifest()
    assert spec["sha256"] == r["frozen_sha256"] == bounds["frozen_sha256"]
    expected = {"network", "head", "decoder", "wide_tail"} | {
        f"{name}{i}" for name in ("E", "D") for i in range(1, 7)
    }
    expected.update(f"F{i}" for i in range(198, 203))
    assert set(r["cases"]) == set(study.CASES)
    for name, c in r["cases"].items():
        assert c["samples"] == spec["cases"][name]["samples"]
        assert c["input_sha256"] != spec["cases"][name]["input_pcm_sha256"]
        assert (
            c["outside_support_identical"]
            and c["native_identity"]
            and c["direct_network_both_identity"]
        )
        assert set(c["baseline"]) == {"local"} and set(c["layers"]) == expected
        before = c["baseline"]["local"]["stems"]
        for layer in c["layers"].values():
            assert set(layer["arms"]) == set(study.ARMS)
            for row in layer["arms"].values():
                assert set(row) == {"local"}
                assert set(row["local"]["stems"]) == set(study.STEMS)
                for stem, track in row["local"]["stems"].items():
                    for region in ("core", "support"):
                        cur = track[region]
                        assert (
                            cur["failed"]
                            == before[stem][region]["failed"] - cur["fixed"] + cur["new"]
                        )
                        assert 0 <= cur["failed_l"] <= cur["failed"]
                    assert (
                        track["full_failed"] - track["support"]["failed"]
                        == before[stem]["full_failed"] - before[stem]["support"]["failed"]
                    )
        assert set(c["wide_all_frames"]) == {*study.ARMS, "all", "trio"}
        for control in c["wide_all_frames"].values():
            assert set(control["local"]) == set(study.STEMS)
            for stem, track in control["local"].items():
                t = track["full"]
                assert t["failed"] == before[stem]["full_failed"] - t["fixed"] + t["new"]
    for modes in bounds["vs_frozen"].values():
        for mode in modes.values():
            rows = [row for case in mode["cases"].values() for row in case.values()]
            assert len(rows) == 25
            assert mode["summary"] == importlib.import_module("study_frame_bounds").ceiling(rows)


def test_trio_applies_only_to_the_selected_stems_in_every_window(study, monkeypatch):
    from types import SimpleNamespace

    nets = {s: torch.nn.Identity() for s in study.STEMS}
    for module in nets.values():
        monkeypatch.setattr(module, "forward", lambda x, wide=False: wide)
    model = SimpleNamespace(unets=nets)
    calls = []

    def separate(model, waveform, *, wide_fft=False, five_stem_cpu_precision=False):
        assert wide_fft != five_stem_cpu_precision
        for _ in range(2):
            calls.append(
                {s for s, layer in model.unets.items() if layer(None, wide=five_stem_cpu_precision)}
            )
        return waveform

    monkeypatch.setattr(study.audio, "separate", separate)
    study.wide_control(model, {}, {})
    assert calls == [
        set(x)
        for x in [("drums",), ("bass",), study.PAIR, study.STEMS, (*study.PAIR, "piano")]
        for _ in range(2)
    ]
    assert not any(net._forward_pre_hooks for net in model.unets.values())
