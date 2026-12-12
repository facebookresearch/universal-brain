# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import mne
import numpy as np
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


def _cache_keys(processor: Processor) -> list[set[str]]:
    extractors: tuple[tp.Any, ...] = (processor.neuro, processor.positions)
    return [set(extractor.infra.cache_dict.keys()) for extractor in extractors]


def test_processor_reads_a_recording_rewritten_at_the_same_path(
    tmp_path: Path,
) -> None:
    names = ["Fz", "Cz", "Pz", "Oz"]
    info = mne.create_info(names, 250.0, "eeg")
    rng = np.random.default_rng(0)
    tokenizer = launch.build_config(["eeg"], size="xtiny")["brain_model_config"]
    processor = Processor.from_tokenizer(tokenizer["tokenizers"]["eeg"])
    path = tmp_path / "recording_raw.fif"
    for montage in (False, True):  # the montage fixed, the file saved again
        signal = 1e-5 * rng.standard_normal((len(names), 250 * 60))
        raw = mne.io.RawArray(signal, info, verbose=False)
        if montage:
            raw.set_montage("colin27_1020")
        raw.save(path, overwrite=True, verbose=False)
        inputs = processor(path, starts=[0.0], duration=2.0)
    fresh = Processor.from_tokenizer(tokenizer["tokenizers"]["eeg"])
    expected = fresh(path, starts=[0.0], duration=2.0)
    for key in ("x", "channel_positions"):
        torch.testing.assert_close(inputs[key], expected[key])
    # an unchanged file keeps its cached preprocessing
    cached = _cache_keys(processor)
    processor(path, starts=[1.0], duration=2.0)
    assert all(cached) and _cache_keys(processor) == cached


def test_processor_keeps_no_cache_of_raw_recordings() -> None:
    names = ["Fz", "Cz", "Pz", "Oz"]
    info = mne.create_info(names, 250.0, "eeg")
    signal = 1e-5 * np.random.default_rng(0).standard_normal((len(names), 250 * 60))
    tokenizer = launch.build_config(["eeg"], size="xtiny")["brain_model_config"]
    processor = Processor.from_tokenizer(tokenizer["tokenizers"]["eeg"])
    for _ in range(2):
        raw = mne.io.RawArray(signal, info, verbose=False).set_montage("colin27_1020")
        processor(raw, starts=[0.0], duration=2.0)
    assert _cache_keys(processor) == [set(), set()]
