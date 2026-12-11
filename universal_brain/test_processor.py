# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import mne
import numpy as np
import pytest
import torch

from . import launch
from .processor import Processor


def test_processor_windows() -> None:
    names = ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P3", "P4"]
    info = mne.create_info(names, 250.0, "eeg")
    signal = 1e-5 * np.random.default_rng(0).standard_normal((len(names), 250 * 60))
    raw = mne.io.RawArray(signal, info, verbose=False).set_montage("colin27_1020")
    tokenizer = launch.build_config(["eeg"], size="xtiny")["brain_model_config"]
    processor = Processor.from_tokenizer(tokenizer["tokenizers"]["eeg"])
    whole = processor(raw)["x"]
    inputs = processor(raw, starts=[1.0, 5.5], duration=2.0)
    assert inputs["x"].shape == (2, len(names), 400)
    assert inputs["channel_positions"].shape == (2, len(names), 3)
    torch.testing.assert_close(inputs["x"][1], whole[0, :, 1100:1500])
    torch.testing.assert_close(processor(raw, duration=2.0)["x"], whole[:, :, :400])


def test_processor_rejects_non_finite_channels() -> None:
    names = ["Fz", "Cz", "Pz", "Oz"]
    info = mne.create_info(names, 250.0, "eeg")
    signal = 1e-5 * np.random.default_rng(0).standard_normal((len(names), 250 * 60))
    signal[2, 250 * 30 : 250 * 31] = np.nan
    raw = mne.io.RawArray(signal, info, verbose=False).set_montage("colin27_1020")
    tokenizer = launch.build_config(["eeg"], size="xtiny")["brain_model_config"]
    processor = Processor.from_tokenizer(tokenizer["tokenizers"]["eeg"])
    with pytest.raises(ValueError, match=r"channel\(s\) \[2\]"):
        processor(raw, starts=[50.0], duration=8.0)
