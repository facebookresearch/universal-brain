# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""torchtitan's MoE kernels, which this model never runs, import triton, absent from
CPU-only torch and macOS: without triton, that one module is replaced before torchtitan
is imported."""

import importlib.util
import sys
import types
import typing as tp

KERNELS = "torchtitan.models.moe.kernels"


def _generate_permute_indices(*args: tp.Any, **kwargs: tp.Any) -> tp.NoReturn:
    raise ImportError("torchtitan's MoE kernels need triton")


def skip_moe_kernels() -> None:
    if KERNELS in sys.modules or importlib.util.find_spec("triton") is not None:
        return
    kernels = types.ModuleType(KERNELS)
    kernels.generate_permute_indices = _generate_permute_indices  # type: ignore[attr-defined]
    sys.modules[KERNELS] = kernels
