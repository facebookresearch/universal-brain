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

import typing as tp
from pathlib import Path

from neuraltrain.models.universal_brain import RELEASE
from neuraltrain.pretrain import (  # noqa: F401  (registers the components)
    device_patching,
    device_pos_embedding,
    encoder,
    extractors,
)

__all__ = ["RELEASE", "load_encoder"]


def load_encoder(
    checkpoint: str | Path = RELEASE,
    config: str | Path | None = None,
    *,
    device: str | None = None,
    **kwargs: tp.Any,
) -> encoder.PretrainedEncoder:
    """The encoder of ``device`` (:func:`~neuraltrain.pretrain.encoder.load_encoder`,
    which takes ``kwargs``) of a release, or of a run's checkpoint and ``config`` (its
    ``config.yaml``)."""
    return encoder.load_encoder(
        checkpoint, None if config is None else Path(config), device=device, **kwargs
    )
