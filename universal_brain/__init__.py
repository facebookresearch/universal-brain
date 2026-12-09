# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Universal Brain Model: one foundation model for EEG, MEG, iEEG, fMRI and fNIRS
recordings.

:func:`load_encoder` loads the released encoder (:data:`RELEASE`), and
:func:`load_processor` its inputs from a recording; :mod:`.launch`
combines the pretraining configs of ``configs/``. The NeuralBench models of the encoders
ship with NeuralBench (``universal_brain_<device>``)."""

from ._no_triton import skip_moe_kernels

skip_moe_kernels()

from .checkpoints import RELEASE, load_encoder  # noqa: E402
from .processor import Processor, load_processor  # noqa: E402

__all__ = ["RELEASE", "Processor", "load_encoder", "load_processor"]
