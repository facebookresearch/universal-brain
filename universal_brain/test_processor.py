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

NAMES = ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P3", "P4"]


def _raw() -> mne.io.RawArray:
    """60 s of 8-channel EEG at 250 Hz."""
    info = mne.create_info(NAMES, 250.0, "eeg")
    signal = 1e-5 * np.random.default_rng(0).standard_normal((len(NAMES), 250 * 60))
    return mne.io.RawArray(signal, info, verbose=False).set_montage("colin27_1020")


def _processor() -> Processor:
    tokenizer = launch.build_config(["eeg"], size="xtiny")["brain_model_config"]
    return Processor.from_tokenizer(tokenizer["tokenizers"]["eeg"])


def test_processor_windows() -> None:
    raw = _raw()
    processor = _processor()
    whole = processor(raw)["x"]
    inputs = processor(raw, starts=[1.0, 5.5], duration=2.0)
    assert inputs["x"].shape == (2, len(NAMES), 400)
    assert inputs["channel_positions"].shape == (2, len(NAMES), 3)
    torch.testing.assert_close(inputs["x"][1], whole[0, :, 1100:1500])
    torch.testing.assert_close(processor(raw, duration=2.0)["x"], whole[:, :, :400])


def test_processor_window_at_the_end() -> None:
    inputs = _processor()(_raw(), starts=[58.0], duration=2.0)
    assert inputs["x"].shape == (1, len(NAMES), 400)


@pytest.mark.parametrize(
    "starts,duration,match",
    [
        ([], 2.0, "starts is empty"),
        ([1.0], 0.0, "duration must be positive"),
        ([-1.0], 2.0, "1 of 1 windows"),
        ([10.0, 59.0], 2.0, "1 of 2 windows"),
        ([2500.0, 15000.0], 2.0, "2 of 2 windows"),  # samples, not seconds
    ],
)
def test_processor_windows_outside_the_recording(
    starts: list[float], duration: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _processor()(_raw(), starts=starts, duration=duration)


def test_processor_windows_with_an_offset() -> None:
    # as the fMRI and fNIRS extractors, which read each window 5 s after its start
    tokenizer = launch.build_config(["eeg"], size="xtiny")["brain_model_config"]
    eeg = tokenizer["tokenizers"]["eeg"]
    eeg["extractor"]["offset"] = 5.0
    processor = Processor.from_tokenizer(eeg)
    raw = _raw()
    whole = processor(raw)["x"]  # the whole recording: read from 0 to 60 s
    assert whole.shape == (1, len(NAMES), 60 * 200)
    assert not (whole[0] == 0).all(0).any()
    first = processor(raw, starts=[-5.0], duration=2.0)["x"]  # read from 0 to 2 s
    torch.testing.assert_close(first, whole[:, :, :400])
    last = processor(raw, starts=[53.0], duration=2.0)["x"]  # read from 58 to 60 s
    torch.testing.assert_close(last, whole[:, :, -400:])
    for starts in ([54.0], [-6.0]):  # read up to 61 s, from -1 s
        with pytest.raises(ValueError, match="read 5 s after their start"):
            processor(raw, starts=starts, duration=2.0)
