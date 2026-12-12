# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Universal Brain Model encoders: a released size, ``xtiny`` to ``base``, from the
Hugging Face Hub (``facebook/universal-brain-<size>``), or a local checkpoint."""

import itertools
import typing as tp
from pathlib import Path

import torch
from neuraltrain.pretrain import (  # noqa: F401  (registers the components)
    device_patching,
    device_pos_embedding,
    encoder,
    extractors,
)
from tqdm.auto import tqdm

__all__ = ["SIZES", "load_encoder"]

Size = tp.Literal["xtiny", "tiny", "small", "base"]
Device = tp.Literal["eeg", "meg", "ieeg", "fmri", "fnirs"]
SIZES: tuple[str, ...] = tp.get_args(Size)


def check_device(device: str) -> None:
    """Raise a ValueError unless ``device`` is one of :data:`Device`."""
    devices = tp.get_args(Device)
    if device not in devices:
        raise ValueError(f"device must be one of {', '.join(devices)}; got {device!r}")


def resolve(
    model: str | Path, revision: str | None = None
) -> tuple[str | Path, Path | None]:
    """The checkpoint of ``model`` and its run's ``config.yaml`` (None for a release):
    a size, from the Hub at ``revision``; a local copy of a release (a folder with its
    ``config.json`` and ``model.safetensors``); or a pretraining run's checkpoint, with
    the ``config.yaml`` of its run folder."""
    if str(model) in SIZES:
        hub = f"hf://facebook/universal-brain-{model}"
        return hub + (f"@{revision}" if revision else ""), None
    path = Path(model).expanduser()
    if revision is not None and path.exists():
        raise ValueError("revision applies to the released sizes only")
    if (path / "config.json").is_file():
        return path, None
    if path.is_file():
        for folder in path.parents[:2]:
            if (folder / "config.yaml").is_file():
                return path, folder / "config.yaml"
        raise ValueError(f"no config.yaml in the run folder of {path}")
    raise ValueError(
        f"model must be one of {', '.join(SIZES)}, or a local checkpoint: a release's "
        f"folder (config.json, model.safetensors) or a run's checkpoint; got {model!r}"
    )


class _OnDevice:
    """Without gradients, each sub-batch moves to the encoder's device and its tokens
    back to the input's, so inputs can stay on the CPU; a progress bar shows when there
    are several sub-batches (``progress``)."""

    progress: bool = True

    def _in_sub_batches(
        self,
        encode: tp.Callable[..., torch.Tensor],
        inputs: tuple[torch.Tensor | None, ...],
        patches: int | None = None,
    ) -> torch.Tensor:
        params = list(self.parameters())  # type: ignore[attr-defined]
        if torch.is_grad_enabled() and (
            any(p.requires_grad for p in params)
            or any(t is not None and t.requires_grad for t in inputs)
        ):
            return super()._in_sub_batches(encode, inputs, patches)  # type: ignore[misc]
        x = inputs[0]
        assert x is not None
        windows = self.max_batch_size or len(x)  # type: ignore[attr-defined]
        budget = encoder.NO_GRAD_BATCH_PATCHES
        if patches is not None and budget is not None:
            windows = min(windows, max(1, budget // patches))
        parts = list(
            zip(
                *(
                    itertools.repeat(None) if t is None else t.split(windows)
                    for t in inputs
                )
            )
        )
        device = params[0].device
        bar = tqdm(
            parts,
            desc="Encoding",
            leave=False,
            disable=not self.progress or len(parts) < 2,
        )
        return torch.cat(
            [
                encode(*(None if t is None else t.to(device) for t in part)).to(x.device)
                for part in bar
            ]
        )


class OnDeviceEncoder(_OnDevice, encoder.PretrainedEncoder):
    pass


class OnDeviceFmriEncoder(_OnDevice, encoder.PretrainedFmriEncoder):
    pass


def on_device(
    wrapped: encoder.PretrainedEncoder, progress: bool = True
) -> encoder.PretrainedEncoder:
    """``wrapped`` (in place) as an :class:`OnDeviceEncoder` or
    :class:`OnDeviceFmriEncoder`."""
    fmri = isinstance(wrapped, encoder.PretrainedFmriEncoder)
    wrapped.__class__ = OnDeviceFmriEncoder if fmri else OnDeviceEncoder
    wrapped.progress = progress  # type: ignore[attr-defined]
    return wrapped


def load_encoder(
    model: Size | str | Path,
    *,
    device: Device,
    revision: str | None = None,
    progress: bool = True,
) -> encoder.PretrainedEncoder:
    """The encoder of ``device`` of ``model``: a released size (``"tiny"``), downloaded
    from the Hugging Face Hub on first use (at ``revision`` if given), or a local
    checkpoint (:func:`resolve`). Without gradients, it takes inputs on any device and
    returns its tokens there, moving one sub-batch at a time to its own device, with a
    progress bar over sub-batches unless ``progress`` is False."""
    check_device(device)
    checkpoint, config = resolve(model, revision)
    loaded = encoder.load_encoder(checkpoint, config, device=device)
    return on_device(loaded, progress=progress)
