# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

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
        """Windows of ``duration`` seconds at ``starts`` (seconds from the first sample
        of ``recording``, a file MNE reads or a CIFTI dtseries for fMRI; by default,
        ``[0.0]``) as the keyword arguments of the encoder: ``x`` (windows, channels,
        samples) and, but for fMRI, ``channel_positions`` (windows, channels, features).

        The extractor reads each window ``offset`` seconds after its start (fMRI and
        fNIRS: 5 s), and what it reads must lie within the recording, within half a
        sample: a window that does not raises a ``ValueError``, as its samples outside
        the recording would be zeros. Without ``duration``, one window reads the whole
        recording (it starts at ``-offset``)."""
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
            # the extractor reads each window offset seconds after its start (fMRI and
            # fNIRS: 5 s, the haemodynamic delay)
            offset = getattr(self.neuro, "offset", None) or 0.0
            if duration is None:  # the whole recording, read from its first sample
                starts, duration = [-offset], event.duration
            elif starts is None:
                starts = [0.0]
            # half a sample of the extractor's output, or else of the recording
            frequency = getattr(self.neuro, "frequency", None) or event.frequency
            _check_windows(starts, duration, event, offset, frequency)  # before reading
            self.neuro.prepare([event])
            x = torch.stack(
                [self.neuro(event, event.start + s, duration) for s in starts]
            )
            inputs = {"x": x.float()}
            if self.positions is not None:
                positions = self.positions(event, event.start, duration)
                inputs["channel_positions"] = positions.expand(len(x), -1, -1)
        return inputs


def _check_windows(
    starts: tp.Sequence[float],
    duration: float,
    event: ns.events.etypes.Event,
    offset: float = 0.0,
    frequency: float | None = None,
) -> None:
    """Raise if no window is asked for, or if a window of ``duration`` seconds at one of
    ``starts``, read ``offset`` seconds later, does not lie within the recording of
    ``event``: the extractor would fill what lies outside with zeros, e.g. for starts
    given in samples rather than seconds. Windows may overflow by half a sample at
    ``frequency``."""
    if len(starts) == 0:
        raise ValueError("starts is empty: give at least one window start")
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")
    tolerance = 0.5 / frequency if frequency else 0.0
    outside = [
        float(s)
        for s in starts
        if s + offset < -tolerance or s + offset + duration > event.duration + tolerance
    ]
    if outside:
        shown = ", ".join(f"{s:g}" for s in outside[:5])
        more = ", ..." if len(outside) > 5 else ""
        read = f", read {offset:g} s after their start," if offset else ""
        raise ValueError(
            f"{len(outside)} of {len(starts)} windows of {duration:g} s{read} do not lie "
            f"within the recording (0 to {event.duration:g} s) and would be zero-filled "
            f"(starts {shown}{more}): starts are in seconds from the first sample of the "
            "recording"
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
