# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import h5py  # type: ignore[import-untyped]
import mne
import numpy as np
import pytest
import torch
from neuralset.extractors.channels import fsaverage_head_to_mni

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


def _write_snirf(path: Path, midpoints: np.ndarray) -> None:
    """Light intensities of one source-detector pair (3 cm) around each midpoint (m)."""
    offset = np.array([0.015, 0.0, 0.0])
    pairs = range(1, len(midpoints) + 1)
    columns = [(pair, wavelength) for wavelength in (1, 2) for pair in pairs]
    noise = np.random.default_rng(0).standard_normal((3000, len(columns)))
    text = h5py.string_dtype()
    with h5py.File(path, "w") as file:
        file.create_dataset("formatVersion", data="1.0", dtype=text)
        tags = file.create_group("nirs/metaDataTags")
        for tag, value in (("SubjectID", "0"), ("LengthUnit", "m"), ("TimeUnit", "s")):
            tags.create_dataset(tag, data=value, dtype=text)
        tags.create_dataset("MeasurementDate", data="2026-01-01", dtype=text)
        tags.create_dataset("MeasurementTime", data="00:00:00Z", dtype=text)
        probe = file.create_group("nirs/probe")
        probe["wavelengths"] = np.array([760.0, 850.0])
        probe["sourcePos3D"] = midpoints - offset
        probe["detectorPos3D"] = midpoints + offset
        probe.create_dataset("sourceLabels", data=[f"S{i}" for i in pairs], dtype=text)
        probe.create_dataset("detectorLabels", data=[f"D{i}" for i in pairs], dtype=text)
        data = file.create_group("nirs/data1")
        data["dataTimeSeries"] = 1.0 + 0.01 * noise
        data["time"] = np.arange(len(noise)) / 10.0
        for column, (pair, wavelength) in enumerate(columns, start=1):
            channel = data.create_group(f"measurementList{column}")
            channel["sourceIndex"] = channel["detectorIndex"] = pair
            channel["wavelengthIndex"] = wavelength
            channel["dataType"] = channel["dataTypeIndex"] = 1  # continuous wave


def test_processor_fnirs_frame(tmp_path: Path) -> None:
    template = mne.channels.make_standard_montage("colin27_1005").get_positions()
    mni = np.array([template["ch_pos"][name] for name in ("C3", "Cz", "P4", "O1")])
    head = mne.transforms.apply_trans(np.linalg.inv(fsaverage_head_to_mni()), mni)
    config = launch.build_config(["eeg", "fnirs"], size="xtiny")["brain_model_config"]
    tokenizers = config["tokenizers"]
    # the same sites, stored in either frame: the same MNI305 positions
    for name, stored, processor in (
        ("head", head, Processor.from_tokenizer(tokenizers["fnirs"])),
        ("mni", mni, Processor.from_tokenizer(tokenizers["fnirs"], fnirs_frame="mni")),
    ):
        path = tmp_path / f"{name}.snirf"
        _write_snirf(path, stored)
        positions = processor(path, duration=30.0)["channel_positions"][0, :, :3]
        expected = np.repeat(mni, 2, axis=0)  # HbO and HbR of each pair
        np.testing.assert_allclose(positions.numpy(), expected, atol=1e-5)
    with pytest.raises(ValueError, match="fnirs_frame must be one of"):
        Processor.from_tokenizer(tokenizers["fnirs"], fnirs_frame="mri")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fNIRS only"):
        Processor.from_tokenizer(tokenizers["eeg"], fnirs_frame="mni")
