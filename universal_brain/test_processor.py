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
from .processor import Processor, _short_recording_error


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


def test_short_recording_error_names_the_minimum_duration() -> None:
    original = ValueError(
        "filter=(0.1, 75.0): highpass (33.0 s FIR) longer than the 20.0 s longest "
        "contiguous segment of <Raw | recording_raw.fif>; set "
        "on_filter_too_long='drop' to skip them."
    )
    error = _short_recording_error(original)
    assert error is not None
    assert "too short" in str(error)
    assert "20.0 s" in str(error)
    assert "longest contiguous segment must be longer than 33 s" in str(error)
    assert "not just the total recording duration" in str(error)
    assert _short_recording_error(ValueError("unrelated")) is None


def test_processor_rejects_short_eeg_recording_with_clear_error() -> None:
    names = ["Fz", "Cz", "Pz", "Oz", "C3", "C4", "P3", "P4"]
    info = mne.create_info(names, 250.0, "eeg")
    signal = 1e-5 * np.random.default_rng(0).standard_normal((len(names), 250 * 20))
    raw = mne.io.RawArray(signal, info, verbose=False).set_montage("colin27_1020")
    tokenizer = launch.build_config(["eeg"], size="xtiny")["brain_model_config"]
    processor = Processor.from_tokenizer(tokenizer["tokenizers"]["eeg"])
    with pytest.raises(ValueError, match="too short.*longer than 33"):
        processor(raw, starts=[0.0], duration=8.0)
