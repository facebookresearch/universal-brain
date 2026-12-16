# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import re
import tempfile
import typing as tp
from pathlib import Path

import mne
import neuralset as ns
import nibabel
import torch
from neuraltrain.pretrain import encoder

from .checkpoints import Device, Size, resolve

__all__ = ["Processor", "load_processor"]

STUDY = "universal_brain.processor"

_FILTER_TOO_LONG = re.compile(
    r"\((?P<filter>[\d.]+) s FIR\) longer than the (?P<segment>[\d.]+) s"
)


def _short_recording_error(error: ValueError) -> ValueError | None:
    """A clearer error for a recording too short for its preprocessing filter, or
    ``None`` when ``error`` is not that failure. The extractor's message points at
    ``on_filter_too_long``, an option ``Processor`` does not expose; what the caller
    can act on is the minimum duration (for EEG and MEG the 0.1 Hz highpass needs a
    33 s FIR, so the longest contiguous segment must be longer than 33 s, not just
    the total recording duration)."""
    match = _FILTER_TOO_LONG.search(str(error))
    if match is None:
        return None
    return ValueError(
        f"Recording is too short to preprocess: its longest contiguous segment is "
        f"{match['segment']} s, but the {match['filter']} s filter used in "
        f"pretraining needs a longest contiguous segment longer than "
        f"{match['filter']} s (for EEG and MEG, the longest contiguous segment "
        f"must be longer than 33 s, not just the total recording duration). "
        f"Original error: {error}"
    )


class Processor:
    """The inputs of a Universal Brain Model encoder from a recording, preprocessed as in
    pretraining by the NeuralSet extractors of its tokenizer: ``neuro`` reads the signal
    and ``positions`` describes its channels (none for fMRI)."""

    def __init__(
        self,
        neuro: ns.extractors.BaseExtractor,
        positions: ns.extractors.BaseExtractor | None,
    ) -> None:
        self.neuro = neuro
        self.positions = positions

    @classmethod
    def from_tokenizer(cls, tokenizer: tp.Mapping[str, tp.Any]) -> "Processor":
        """The processor of a tokenizer config (``brain_model_config.tokenizers.<device>``),
        which keeps each preprocessed recording in memory."""
        extractor = dict(tokenizer["extractor"], infra={"keep_in_ram": True})
        neuro = ns.extractors.BaseExtractor.model_validate(extractor)
        position = tokenizer["patchifiers"]["space"].get("position_extractor")
        if position is None:
            return cls(neuro, None)
        position = {k: v for k, v in position.items() if k != "neuro"}
        position["infra"] = {"keep_in_ram": True}
        if "frames" in position:  # fNIRS: optodes in MNE's head frame
            frames = position["frames"]
            position["frames"] = {**frames, "head": [*frames.get("head", []), STUDY]}
        return cls(
            neuro, ns.extractors.BaseExtractor.model_validate(position).build(neuro)
        )

    def __call__(
        self,
        recording: str | Path | mne.io.BaseRaw,
        starts: tp.Sequence[float] | None = None,
        duration: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Windows of ``duration`` seconds (by default, the whole recording) at ``starts``
        (seconds from the first sample of ``recording``, a file MNE reads or a CIFTI
        dtseries for fMRI; by default, ``[0.0]``) as the keyword arguments of the encoder:
        ``x`` (windows, channels, samples) and, but for fMRI, ``channel_positions``
        (windows, channels, features)."""
        if isinstance(recording, mne.io.BaseRaw):
            if self.neuro.event_types == "Fnirs":
                raise TypeError(
                    "fNIRS recordings are read from their file (.snirf, NIRx .hdr, "
                    "Hitachi .csv or Boxy .txt), not from an mne.io.Raw"
                )
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "recording_raw.fif"
                recording.save(path, verbose=False)
                return self(path, starts, duration)
        if starts is not None and duration is None:
            raise ValueError(f"starts={starts} needs a duration")
        fields: dict[str, tp.Any] = dict(start="auto")
        if self.neuro.event_types == "Fmri":
            step = nibabel.load(recording).header.get_axis(0).step  # TR, s
            fields = dict(start=0.0, frequency=1 / step, space="fsLR")
        event_class = getattr(ns.events.etypes, self.neuro.event_types)
        with mne.utils.use_log_level("WARNING"):
            event = event_class(
                filepath=str(recording),
                timeline=str(recording),
                subject="0",
                extra={"study": STUDY},
                **fields,
            )
            try:
                self.neuro.prepare([event])
                if starts is None:
                    starts = [0.0]
                if duration is None:
                    duration = event.duration
                x = torch.stack(
                    [self.neuro(event, event.start + s, duration) for s in starts]
                )
                inputs = {"x": x.float()}
                if self.positions is not None:
                    positions = self.positions(event, event.start, duration)
                    inputs["channel_positions"] = positions.expand(len(x), -1, -1)
            except ValueError as error:
                short = _short_recording_error(error)
                if short is None:
                    raise
                raise short from error
        return inputs


def load_processor(
    model: Size | str | Path, *, device: Device, revision: str | None = None
) -> Processor:
    """The :class:`Processor` of the encoder that :func:`~.load_encoder` loads with the
    same arguments."""
    checkpoint, config = resolve(model, revision)
    if config is None:
        experiment = encoder.read_release_config(checkpoint)
    else:
        experiment = encoder.upgrade_config(encoder.read_config(config))
    tokenizers = experiment["brain_model_config"]["tokenizers"]
    return Processor.from_tokenizer(
        tokenizers[encoder.neuro_modality(tokenizers, device)]
    )
