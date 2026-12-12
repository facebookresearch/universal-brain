# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import warnings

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


def _eeg_processor() -> Processor:
    tokenizer = launch.build_config(["eeg"], size="xtiny")["brain_model_config"]
    return Processor.from_tokenizer(tokenizer["tokenizers"]["eeg"])


def _raw(names: list[str], montage: bool = True) -> mne.io.RawArray:
    info = mne.create_info(names, 250.0, "eeg")
    signal = 1e-5 * np.random.default_rng(0).standard_normal((len(names), 250 * 60))
    raw = mne.io.RawArray(signal, info, verbose=False)
    return raw.set_montage("colin27_1020", on_missing="ignore") if montage else raw


def test_processor_warns_of_channels_without_a_position() -> None:
    processor = _eeg_processor()
    names = ["Fz", "Cz", "Pz", "EEG Oz-REF"]  # a name the montage does not know
    with pytest.warns(
        UserWarning, match=r"1 of 4 channels have no position \(rows \[3\]"
    ):
        inputs = processor(_raw(names), starts=[0.0], duration=2.0)
    assert inputs["channel_positions"].shape == (1, 4, 3)
    # every channel positioned, or none (the unknown code): no warning
    for raw in (_raw(["Fz", "Cz", "Pz", "Oz"]), _raw(names, montage=False)):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", r".* channels have no position")
            processor(raw, starts=[0.0], duration=2.0)
