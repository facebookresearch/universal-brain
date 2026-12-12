# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""On Ampere or newer GPUs the encoder's attention runs torch's packed-sequence
``varlen_attn``, a FlashAttention kernel, absent from torch's Windows CUDA wheels
(``RuntimeError: USE_FLASH_ATTENTION was not enabled for build``): without it, the
attention modules take their other path, ``scaled_dot_product_attention`` per window,
as on the CPU and on older GPUs."""

import torch
from neuraltrain.models._titan import Attention


def use_sdpa_without_flash(module: torch.nn.Module) -> int:
    """The number of attention modules of ``module`` switched to SDPA: those on the
    varlen path, or none when this torch build has FlashAttention."""
    if torch.backends.cuda.is_flash_attention_available():
        return 0
    switched = 0
    for layer in module.modules():
        if isinstance(layer, Attention) and layer.varlen:
            layer.varlen = False
            switched += 1
    return switched
