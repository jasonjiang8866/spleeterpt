"""Check model routing and full/bounded reconstruction on CPU and, if present, CUDA."""

import importlib
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch

from spleeterpt.audio import separate
from spleeterpt.cli import _cuda_precision
from spleeterpt.config import ModelConfig
from spleeterpt.model import Spleeter
from spleeterpt.streaming import separate_file


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("five_stem_precision").FiveStemPrecision


@pytest.fixture
def model(tiny_config):
    cfg = replace(
        tiny_config,
        instruments=ModelConfig.preset(5).instruments,
        mask_activation="softmax",
        encoder_activation="elu",
        decoder_activation="elu",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return Spleeter(cfg).eval()


def test_reject_unsupported_probe(probe, tiny_config, model):
    with pytest.raises(ValueError, match="Unknown"):
        probe(model, "d6")
    with pytest.raises(ValueError, match="five-stem"):
        probe(Spleeter(tiny_config), "fft64")
    with pytest.raises(ValueError, match="FP32"):
        probe(model.half(), "d6_piano_drums")


def test_precision_probe_isolates_policy_and_eval_state(probe, model):
    model.train()
    p = probe(model, "d6_piano_drums")
    assert model.training and not p.model.training
    assert all(a is b for a, b in zip(model.parameters(), p.parameters(), strict=True))
    assert not any(layer._forward_pre_hooks for layer in model.modules())
    p.train()
    with pytest.raises(RuntimeError, match="inference-only"):
        p(torch.zeros(1, 2, 64, 64))


@pytest.mark.parametrize("policy", ["fft64", "d6_piano_drums", "all_tail"])
def test_exact_operator_selection(probe, model, policy):
    p = probe(model, policy)
    widened = []

    def observe(name, layer, args, kwargs, output):
        assert args[0].dtype == output.dtype == torch.float32
        if kwargs.get("wide"):
            widened.append(name)

    for name, layer in p.model.named_modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            layer.register_forward_hook(partial(observe, name), with_kwargs=True)
    p(torch.rand(1, 2, 64, 64))
    expected = []
    for stem in model.config.instruments:
        if policy != "fft64":
            expected.append(f"unets.{stem}.decoder.5")
        if policy == "all_tail" or policy == "d6_piano_drums" and stem in {"piano", "drums"}:
            expected.append(f"unets.{stem}.output")
    assert widened == expected


@pytest.mark.parametrize("policy", ["fft64", "d6_piano_drums", "all_tail"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
@pytest.mark.parametrize("overlap_add", ["tail", "frames"])
@pytest.mark.parametrize("inverse_batch", ["native", "pad-long-tail"])
def test_full_and_bounded_against_independent_bindings(
    tmp_path, model, probe, policy, device, overlap_add, inverse_batch
):
    # Exercise two complete windows, overlap-add and a partial FFT tail.
    c = model.config
    wave = torch.randn(
        2, 2 * c.segment_frames * c.hop_length + 137, generator=torch.Generator().manual_seed(17)
    )
    source = tmp_path / "mix.wav"
    sf.write(source, wave.T.numpy(), c.sample_rate, subtype="FLOAT")
    model.to(device)
    p = probe(model, policy)
    with _cuda_precision() if device == "cuda" else nullcontext():
        actual = separate(p, wave, wide_fft=True)
        files = separate_file(
            p,
            source,
            tmp_path / "actual",
            wide_fft=True,
            overlap_add=overlap_add,
            synthesis_fft_batch_policy=inverse_batch,
        )
        with ExitStack() as bindings:
            # Same selection as the earlier CPU study via independent forward bindings.
            for stem, net in model.unets.items():
                layers = []
                if policy != "fft64":
                    layers.append(net.decoder[5])
                if (
                    policy == "all_tail"
                    or policy == "d6_piano_drums"
                    and stem in {"piano", "drums"}
                ):
                    layers.append(net.output)
                for layer in layers:
                    bindings.enter_context(
                        patch.object(layer, "forward", partial(layer.forward, wide=True))
                    )
            expected = separate(model, wave, wide_fft=True)
            refs = separate_file(
                model,
                source,
                tmp_path / "reference",
                wide_fft=True,
                overlap_add=overlap_add,
                synthesis_fft_batch_policy=inverse_batch,
            )
    assert set(files) == set(actual) == set(c.instruments)
    for stem in c.instruments:
        assert actual[stem].shape == wave.shape and torch.isfinite(actual[stem]).all()
        assert torch.equal(actual[stem], expected[stem])
        observed, rate = sf.read(files[stem], dtype="float32")
        assert rate == c.sample_rate and observed.shape == tuple(wave.T.shape)
        assert np.isfinite(observed).all()
        assert np.array_equal(observed, sf.read(refs[stem], dtype="float32")[0])
