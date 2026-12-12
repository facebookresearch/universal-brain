# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import typing as tp
import warnings
from pathlib import Path

import mne
import neuralset as ns
import nibabel
import torch
from neuraltrain.pretrain import encoder

from .checkpoints import Device, Size, resolve

__all__ = ["Processor", "load_processor"]

STUDY = "universal_brain.processor"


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
                _warn_unpositioned(positions)
                inputs["channel_positions"] = positions.expand(len(x), -1, -1)
        return inputs


def _warn_unpositioned(positions: torch.Tensor) -> None:
    """Warn of the channels without a position: their rows hold the padding value of
    the position extractors, so the encoder takes them for padding channels and
    returns zero tokens for them, which also count in a mean over the tokens. (A
    recording without any position is encoded with the unknown-position code
    instead, and iEEG and fNIRS encode a missing position as unknown.)"""
    invalid = (positions == ns.extractors.ChannelPositions.INVALID_VALUE).all(dim=-1)
    if invalid.any():
        rows = invalid.nonzero().flatten().tolist()
        warnings.warn(
            f"{len(rows)} of {len(invalid)} channels have no position (rows {rows} of "
            "x): the encoder reads them as padding and returns zero tokens for them. "
            "Set the recording's montage (e.g. raw.set_montage) with names that match "
            "its channels.",
            # point at the caller's line, also through the call made for a Raw
            skip_file_prefixes=(str(Path(__file__).parent),),
        )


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
