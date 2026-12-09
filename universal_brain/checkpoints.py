# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Universal Brain Model checkpoints: a release on the Hugging Face Hub
(``hf://facebook/universal-brain-base[@<revision>]``, the encoder only) or a local copy
of one (a folder with its ``config.json`` and ``model.safetensors``), or the checkpoint
of a training run (with the run's ``config.yaml``), read by
:mod:`neuraltrain.pretrain.encoder`."""

import itertools
import typing as tp
from pathlib import Path

import torch
from neuraltrain.models.universal_brain import RELEASE
from neuraltrain.pretrain import (  # noqa: F401  (registers the components)
    device_patching,
    device_pos_embedding,
    encoder,
    extractors,
)
from tqdm.auto import tqdm

__all__ = ["RELEASE", "load_encoder"]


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
    checkpoint: str | Path = RELEASE,
    config: str | Path | None = None,
    *,
    device: str | None = None,
    progress: bool = True,
    **kwargs: tp.Any,
) -> encoder.PretrainedEncoder:
    """The encoder of ``device`` (:func:`~neuraltrain.pretrain.encoder.load_encoder`,
    which takes ``kwargs``) of a release, or of a run's checkpoint and ``config`` (its
    ``config.yaml``). Without gradients, it takes inputs on any device and returns its
    tokens there, moving one sub-batch at a time to its own device, with a progress bar
    over sub-batches unless ``progress`` is False."""
    loaded = encoder.load_encoder(
        checkpoint, None if config is None else Path(config), device=device, **kwargs
    )
    return on_device(loaded, progress=progress)
