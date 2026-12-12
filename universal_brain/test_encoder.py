# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pickle
import typing as tp
from pathlib import Path

import pytest
import torch
import yaml
from neuralset.extractors import MegChannelPositions, Pulse
from neuraltrain.models._titan import Attention
from neuraltrain.models.transformer import TitanTransformer
from neuraltrain.pretrain.encoder import (
    checkpoint_activations,
    load_pretrained_model,
    sub_batch,
    wrap_encoder,
)
from neuraltrain.pretrain.model import PretrainedModel
from neuraltrain.pretrain.tokenizer import Tokenizer
from neuraltrain.pretrain.utils import FeatureSpec

from . import launch
from ._no_flash import use_sdpa_without_flash
from .checkpoints import load_encoder, on_device, resolve
from .processor import load_processor

_FMRI_SPEC = {"kind": "continuous", "in_dim": 8, "shape": (8, 6), "frequency": 1.0}


def _brain_config(device: str) -> dict:
    brain = launch.build_config([device], size="xtiny")["brain_model_config"]
    brain["tokenizers"] = {"neuro": brain["tokenizers"][device]}
    return brain


def _fmri_brain_config() -> dict:
    brain = _brain_config("fmri")
    # 8 vertices: any space patchifier exercises the wrapper
    brain["tokenizers"]["neuro"]["patchifiers"]["space"] = {
        "name": "NonOverlapping",
        "dim": 1,
        "patch_size": 4,
    }
    return brain


def _fmri_model() -> tuple[PretrainedModel, tp.Any]:
    model_config = PretrainedModel(**_fmri_brain_config())
    spec = FeatureSpec(**_FMRI_SPEC)
    model = model_config.build(
        feature_specs={"neuro": spec},
        tokenizers={"neuro": model_config.tokenizers["neuro"]},
    )
    return model_config, model


def test_checkpoint_loads_with_another_tokenizer_unbuildable(tmp_path: Path) -> None:
    _, model = _fmri_model()
    brain = _fmri_brain_config()
    # an extractor renamed since: unbuildable
    brain["tokenizers"]["stim"] = {"extractor": {"name": "HuggingFaceAlignedText"}}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.dump({"brain_model_config": brain}), encoding="utf8")
    checkpoint = tmp_path / "best.ckpt"
    state = {f"model.{key}": value for key, value in model.state_dict().items()}
    build_args = {"feature_specs": {"neuro": _FMRI_SPEC}}
    torch.save({"model_build_args": build_args, "state_dict": state}, checkpoint)

    loaded = load_pretrained_model(checkpoint, config).state_dict()
    assert loaded.keys() == model.state_dict().keys()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded[key], value)


def _assert_checkpointing_keeps_outputs_and_gradients(
    model: tp.Any, x: torch.Tensor, device: str | None = None, **inputs: tp.Any
) -> None:
    """The wrapped encoder's train-mode outputs and gradients, with vs without."""
    results = []
    for checkpointing in (False, True):
        encoder = wrap_encoder(
            model, device=device, activation_checkpointing=checkpointing
        )
        encoder.train()
        torch.manual_seed(0)  # the same draws, where training draws (e.g. channels)
        out = encoder(x, **inputs)
        out.square().mean().backward()
        grads = {k: p.grad for k, p in encoder.named_parameters() if p.grad is not None}
        results.append((out.detach(), grads, str(encoder)))
    (plain, plain_grads, plain_repr), (ckpt, ckpt_grads, ckpt_repr) = results
    assert "CheckpointWrapper" in ckpt_repr and "CheckpointWrapper" not in plain_repr
    torch.testing.assert_close(ckpt, plain)
    assert plain_grads.keys() == {
        k.replace("_checkpoint_wrapped_module.", "") for k in ckpt_grads
    }
    for key, grad in ckpt_grads.items():
        torch.testing.assert_close(
            grad, plain_grads[key.replace("_checkpoint_wrapped_module.", "")]
        )


def test_activation_checkpointing_keeps_outputs_and_gradients() -> None:
    _, model = _fmri_model()
    _assert_checkpointing_keeps_outputs_and_gradients(
        model, torch.randn(2, 8, 5), device="fmri"
    )


def test_activation_checkpointing_with_padded_channels() -> None:
    bmc = _brain_config("meg")
    bmc["encoder_dim"] = 32
    bmc["encoder"] = {
        "depth": 2,
        "heads": 2,
        "pos_embed": "none",
    }
    neuro = bmc["tokenizers"]["neuro"]
    n_channels, n_times = 9, 2 * neuro["patchifiers"]["time"]["patch_size"]
    spec = FeatureSpec(
        kind="continuous",
        in_dim=n_channels * n_times,
        static=False,
        shape=(n_channels, n_times),
        frequency=neuro["extractor"]["frequency"],
    )
    model_config = PretrainedModel(**bmc)
    model = model_config.build(
        feature_specs={"neuro": spec},
        tokenizers={"neuro": model_config.tokenizers["neuro"]},
    )
    positions = torch.randn(2, n_channels, MegChannelPositions.N_FEATURES)
    positions[:, -2:] = MegChannelPositions.INVALID_VALUE
    x = torch.randn(2, n_channels, n_times)
    x[:, -2:] = 0
    _assert_checkpointing_keeps_outputs_and_gradients(
        model, x, channel_positions=positions
    )


def test_fmri_encoder_runs_without_channel_positions() -> None:
    model_config, model = _fmri_model()
    tokens = wrap_encoder(model, device="fmri")(torch.randn(2, 8, 5))
    # 5 samples: 3 patches of 2
    assert tokens.shape == (2, 2 * 3, model_config.encoder_dim)


def test_fmri_encoder_tokens_sit_at_their_samples_times() -> None:
    encoder = wrap_encoder(_fmri_model()[1], device="fmri")
    x = torch.randn(2, 8, 5)

    def times(tr: float) -> torch.Tensor:
        seconds = torch.arange(5.0) * tr
        return torch.stack([seconds, torch.ones(5)], dim=-1).expand(2, -1, -1)

    with torch.no_grad():
        torch.testing.assert_close(encoder(x), encoder(x, sample_times=times(1.0)))
        assert not torch.allclose(encoder(x), encoder(x, sample_times=times(2.0)))


def test_wrapper_reads_every_channel_of_a_subsampling_encoder() -> None:
    patch = {"name": "NonOverlapping", "dim": -1, "patch_size": 5, "pos_embed": None}
    space = {
        "name": "NonOverlapping",
        "dim": 1,
        "num_patches": "all",
        "num_sampled_patches": 2,
        "pos_embed": None,
        # a FEATURE_LAYOUT without region or type columns: positions pass as is
        "position_extractor": {"name": "MegChannelPositions"},
    }
    tokenizer = Tokenizer(extractor=Pulse(), patchifiers={"space": space, "time": patch})
    config = PretrainedModel(
        tokenizers={"neuro": tokenizer},
        encoder={"depth": 1, "heads": 2, "pos_embed": "none"},
        encoder_dim=64,
    )
    spec = FeatureSpec(kind="continuous", in_dim=4, shape=(4, 10))
    wrapper = wrap_encoder(config.build({"neuro": spec}))
    x, positions = torch.randn(2, 4, 10), torch.randn(2, 4, 8)
    for mode in (wrapper.train, wrapper.eval):
        assert mode()(x, channel_positions=positions).shape[1] == 4 * 2


def test_encoder_zeroes_the_tokens_of_padded_channels() -> None:
    space = {
        "name": "NonOverlapping",
        "dim": 1,
        "patch_size": 1,
        "position_extractor": {"name": "MegChannelPositions"},
    }
    patch = {"name": "NonOverlapping", "dim": -1, "patch_size": 5, "pos_embed": None}
    tokenizer = Tokenizer(extractor=Pulse(), patchifiers={"space": space, "time": patch})
    config = PretrainedModel(
        tokenizers={"neuro": tokenizer},
        encoder={"depth": 1, "heads": 2, "pos_embed": "none"},
        encoder_dim=64,
    )
    model = config.build(
        {"neuro": FeatureSpec(kind="continuous", in_dim=4, shape=(4, 10))}
    )
    encoder = wrap_encoder(model).eval()
    x, positions = torch.randn(2, 4, 10), torch.randn(2, 4, 8)
    x[0, 2:] = 0.0  # sample 0: two channels, padded to four
    positions[0, 2:] = MegChannelPositions.INVALID_VALUE

    with torch.no_grad():
        tokens = encoder(x, channel_positions=positions)
        alone = encoder(x[:1, :2], channel_positions=positions[:1, :2])
    real = tokens.abs().amax(dim=-1) > 0
    assert real.sum(dim=1).tolist() == [2 * 2, 4 * 2]  # 2 time patches
    torch.testing.assert_close(tokens[0, real[0]], alone[0])


def test_variants_add_their_tokens_after_the_neuro_ones() -> None:
    space = {
        "name": "NonOverlapping",
        "dim": 1,
        "patch_size": 1,
        "position_extractor": {"name": "MegChannelPositions"},
    }
    tokenizers = {  # 0.5 s patches at 20 and 4 Hz
        name: Tokenizer(
            extractor=Pulse(),
            patchifiers={
                "space": space,
                "time": {"name": "NonOverlapping", "dim": -1, "patch_size": size},
            },
        )
        for name, size in (("neuro", 10), ("envelope", 2))
    }
    model = PretrainedModel(
        tokenizers=tokenizers,
        encoder={"depth": 1, "heads": 2, "pos_embed": "none"},
        encoder_dim=64,
    ).build(
        {
            "neuro": FeatureSpec(kind="continuous", in_dim=4, shape=(4, 20)),
            "envelope": FeatureSpec(kind="continuous", in_dim=4, shape=(4, 4)),
        }
    )
    encoder = wrap_encoder(model, variants=["envelope"]).eval()
    alone = wrap_encoder(model).eval()
    x, positions, envelope = (
        torch.randn(2, 4, 20),
        torch.randn(2, 4, 8),
        torch.randn(2, 4, 4),
    )
    with torch.no_grad():
        tokens = encoder(x, positions, neuro_variants={"envelope": envelope})
        other = encoder(x, positions, neuro_variants={"envelope": -envelope})
        neuro = alone(x, channel_positions=positions)
        without = encoder(x, positions)
        zero = encoder(x, positions, neuro_variants={"envelope": envelope * 0})
    assert tokens.shape == (
        2,
        2 * 4 * 2,
        64,
    )  # neuro then envelope: 4 channels x 2 patches
    assert not torch.allclose(tokens[:, :8], other[:, :8])
    torch.testing.assert_close(without, neuro)
    torch.testing.assert_close(zero[:, :8], neuro)
    assert not zero[:, 8:].any()
    with pytest.raises(ValueError, match="x's windows and channels"):
        encoder(x, positions, neuro_variants={"envelope": envelope[:, :3]})
    with pytest.raises(ValueError, match=r"\['band'\] not in"):
        encoder(x, positions, neuro_variants={"band": envelope})


def test_activation_checkpointing_with_a_padding_mask() -> None:
    encoder = checkpoint_activations(TitanTransformer(depth=2, heads=2).build(32))
    x = torch.randn(4, 10, 32, requires_grad=True)
    mask = torch.ones(4, 10, dtype=torch.bool)
    mask[:, 7:] = False
    encoder(x, mask=mask).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def _time_patched_wrapper():
    """A tiny MEG-like encoder of 5-sample time patches timed in seconds."""
    time = {
        "name": "NonOverlapping",
        "dim": -1,
        "patch_size": 5,
        "pos_embed": {"name": "TimeInSeconds", "base": 80.0, "max_frequency": 10.0},
    }
    space = {
        "name": "NonOverlapping",
        "dim": 1,
        "num_patches": "all",
        "pos_embed": None,
        "position_extractor": {"name": "MegChannelPositions"},
    }
    tokenizer = Tokenizer(extractor=Pulse(), patchifiers={"space": space, "time": time})
    config = PretrainedModel(
        tokenizers={"neuro": tokenizer},
        encoder={"depth": 1, "heads": 2, "pos_embed": "none"},
        encoder_dim=32,
    )
    spec = FeatureSpec(kind="continuous", in_dim=4, shape=(4, 15), frequency=10.0)
    return wrap_encoder(config.build({"neuro": spec}))


def _outputs_and_gradients(encoder, *args, seed: int = 0, **kwargs):
    encoder.train()
    for p in encoder.parameters():
        p.grad = None
    torch.manual_seed(seed)
    out = encoder(*args, **kwargs)
    out.square().mean().backward()
    grads = {k: p.grad for k, p in encoder.named_parameters() if p.grad is not None}
    return out.detach(), grads


def _assert_same(results, expected) -> None:
    (out, grads), (expected_out, expected_grads) = results, expected
    torch.testing.assert_close(out, expected_out)
    assert grads.keys() == expected_grads.keys()
    for key, grad in expected_grads.items():
        torch.testing.assert_close(grads[key], grad)


def _recording_sizes(encoder) -> list[int]:
    """The batch sizes ``encoder`` encodes at once, appended as it runs."""
    sizes: list[int] = []
    encode = encoder._encode

    def recorded(x, *args, **kwargs):
        sizes.append(x.shape[0])
        return encode(x, *args, **kwargs)

    encoder._encode = recorded
    return sizes


def test_sub_batches_keep_the_outputs_and_gradients_of_the_whole_batch() -> None:
    wrapper = _time_patched_wrapper()
    torch.manual_seed(0)
    x, positions = torch.randn(5, 4, 15), torch.randn(5, 4, 8)
    whole = _outputs_and_gradients(wrapper, x, channel_positions=positions)
    patches = 4 * 3  # 4 channels x 3 time patches
    for windows in (1, 2, 5, 8):  # sub-batches of 2, 2, 1 for 2; none from 5 on
        batched = sub_batch(wrapper, max_batch_patches=windows * patches)
        _assert_same(
            _outputs_and_gradients(batched, x, channel_positions=positions), whole
        )
    # the cache key (str(model)) and the pickle's digest tell them apart
    assert "max_batch_patches=24" in repr(sub_batch(wrapper, max_batch_patches=24))
    assert "max_batch_patches" not in repr(wrapper)
    assert wrapper.max_batch_patches is None and wrapper.max_batch_size is None
    with pytest.raises(ValueError):
        sub_batch(wrapper, max_batch_patches=0)


def test_sub_batches_hold_their_patch_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from neuraltrain.pretrain import encoder

    torch.manual_seed(0)
    x, positions = torch.randn(6, 4, 15), torch.randn(6, 4, 8)
    patches = 4 * 3
    batched = sub_batch(_time_patched_wrapper(), max_batch_patches=2 * patches + 1)
    sizes = _recording_sizes(batched)
    _outputs_and_gradients(batched, x, channel_positions=positions)
    assert sizes[:3] == [2, 2, 2]  # then their recomputation
    # without gradients (also a frozen encoder in training): the no-grad budget
    monkeypatch.setattr(encoder, "NO_GRAD_BATCH_PATCHES", 4 * patches)
    for frozen in (False, True):
        sizes.clear()
        batched.requires_grad_(not frozen)
        with torch.set_grad_enabled(frozen):
            batched(x, channel_positions=positions)
        assert sizes == [4, 2]
    # no training budget: the whole batch at once, as before sub_batch
    sizes = _recording_sizes(wrapper := _time_patched_wrapper())
    _outputs_and_gradients(wrapper, x, channel_positions=positions)
    assert sizes == [6]


def test_sub_batches_of_fmri_windows_keep_their_sample_times() -> None:
    encoder = wrap_encoder(_fmri_model()[1], device="fmri")
    torch.manual_seed(0)
    x = torch.randn(3, 8, 5)
    times = torch.stack([torch.arange(5.0) * 2, torch.ones(5)], dim=-1)
    times = times.expand(3, -1, -1).clone()
    times[1, :, 0] += 3.0  # one window starting later
    whole = _outputs_and_gradients(encoder, x, sample_times=times)
    _assert_same(
        _outputs_and_gradients(
            sub_batch(encoder, max_batch_size=2), x, sample_times=times
        ),
        whole,
    )
    # 2 surface patches (8 vertices in patches of 4) x time patches per window
    patches = 2 * -(-5 // encoder.time_patch_size)
    batched = sub_batch(encoder, max_batch_patches=2 * patches)
    sizes = _recording_sizes(batched)
    _assert_same(_outputs_and_gradients(batched, x, sample_times=times), whole)
    assert sizes[:2] == [2, 1]


def test_on_device_encoders_keep_the_tokens_and_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neuraltrain.pretrain import encoder

    torch.manual_seed(0)
    x, positions = torch.randn(6, 4, 15), torch.randn(6, 4, 8)
    wrapper = _time_patched_wrapper()
    whole = _outputs_and_gradients(wrapper, x, channel_positions=positions)
    with torch.no_grad():
        expected = wrapper.eval()(x, channel_positions=positions)
    moved = on_device(wrapper)
    assert type(pickle.loads(pickle.dumps(moved))) is type(moved)
    _assert_same(_outputs_and_gradients(moved, x, channel_positions=positions), whole)
    monkeypatch.setattr(encoder, "NO_GRAD_BATCH_PATCHES", 4 * 4 * 3)
    sizes = _recording_sizes(moved.eval())
    with torch.no_grad():
        torch.testing.assert_close(moved(x, channel_positions=positions), expected)
    assert sizes == [4, 2]
    fmri = wrap_encoder(_fmri_model()[1], device="fmri").eval()
    with torch.no_grad():
        expected = fmri(x := torch.randn(3, 8, 5))
        torch.testing.assert_close(on_device(fmri, progress=False)(x), expected)


def _on_varlen(module: torch.nn.Module) -> int:
    """The number of attention modules of ``module`` on the varlen (flash) path."""
    return sum(isinstance(m, Attention) and m.varlen for m in module.modules())


def test_attention_runs_on_sdpa_without_flash_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash = "is_flash_attention_available"
    wrapper = _time_patched_wrapper().eval()
    layers = _on_varlen(wrapper)
    assert layers  # heads of 16 dimensions: on the varlen path
    x, positions = torch.randn(2, 4, 15), torch.randn(2, 4, 8)
    with torch.no_grad():
        expected = wrapper(x, channel_positions=positions)
    monkeypatch.setattr(torch.backends.cuda, flash, lambda: True)
    assert use_sdpa_without_flash(wrapper) == 0
    assert _on_varlen(wrapper) == layers
    monkeypatch.setattr(torch.backends.cuda, flash, lambda: False)  # Windows wheels
    assert use_sdpa_without_flash(wrapper) == layers
    assert not _on_varlen(wrapper)
    assert use_sdpa_without_flash(wrapper) == 0  # none left to switch
    with torch.no_grad():
        torch.testing.assert_close(wrapper(x, channel_positions=positions), expected)


def test_loaded_encoders_run_on_sdpa_without_flash_attention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, model = _fmri_model()
    config = tmp_path / "config.yaml"
    brain = {"brain_model_config": _fmri_brain_config()}
    config.write_text(yaml.dump(brain), encoding="utf8")
    checkpoint = tmp_path / "best.ckpt"
    state = {f"model.{key}": value for key, value in model.state_dict().items()}
    build_args = {"feature_specs": {"neuro": _FMRI_SPEC}}
    torch.save({"model_build_args": build_args, "state_dict": state}, checkpoint)
    flash = "is_flash_attention_available"
    monkeypatch.setattr(torch.backends.cuda, flash, lambda: True)
    assert _on_varlen(load_encoder(checkpoint, device="fmri"))
    monkeypatch.setattr(torch.backends.cuda, flash, lambda: False)
    assert not _on_varlen(load_encoder(checkpoint, device="fmri"))


def test_models_are_sizes_or_local_checkpoints(tmp_path: Path) -> None:
    assert resolve("tiny") == ("hf://facebook/universal-brain-tiny", None)
    assert resolve("xtiny", "v0.1")[0] == "hf://facebook/universal-brain-xtiny@v0.1"
    release = tmp_path / "release"
    release.mkdir()
    (release / "config.json").write_text("{}")
    assert resolve(release) == (release, None)
    run = tmp_path / "run"
    (run / "epochs").mkdir(parents=True)
    (run / "config.yaml").write_text("{}")
    (ckpt := run / "epochs" / "epoch=119.ckpt").touch()
    assert resolve(str(ckpt)) == (ckpt, run / "config.yaml")
    with pytest.raises(ValueError, match="released sizes only"):
        resolve(release, "v0.1")
    for load in (load_encoder, load_processor):
        for model in ("large", "hf://facebook/universal-brain-tiny", tmp_path / "x"):
            with pytest.raises(ValueError, match="must be one of"):
                load(model, device="eeg")
