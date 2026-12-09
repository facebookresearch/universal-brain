# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import copy
import logging
import types

import mne
import neuralset as ns
import numpy as np
import pytest
import torch
from neuralfetch.utils import fnirs_placement
from neuralset.extractors.channels import fsaverage_head_to_mni
from neuraltrain.pretrain.device_patching import SourceDetectorPairs
from neuraltrain.pretrain.device_pos_embedding import ChannelFeatureEmbeddings
from neuraltrain.pretrain.encoder import wrap_encoder
from neuraltrain.pretrain.extractors import FnirsChannelFeatures
from neuraltrain.pretrain.model import PretrainedModel
from neuraltrain.pretrain.named import NamedTensor
from neuraltrain.pretrain.pos_embedding import ChannelPositionEmbeddings
from neuraltrain.pretrain.utils import FeatureSpec
from torch import nn

from . import launch

INVALID = FnirsChannelFeatures.INVALID_VALUE
NAMES = ("Fpz", "C3", "Cz", "T8", "P4", "O1")
FIDUCIALS = {"nasion": [0.0, 0.1, 0.0], "lpa": [-0.08, 0.0, 0.0], "rpa": [0.08, 0.0, 0.0]}


def _colin27() -> np.ndarray:
    positions = mne.channels.make_standard_montage("colin27_1005").get_positions()
    return np.array([positions["ch_pos"][name] for name in NAMES])


def _rows(
    extractor: FnirsChannelFeatures,
    study: str,
    mids: np.ndarray,
    dig: list | None = None,
    ch_names: list[str] | None = None,
    separation: float = 0.0,
) -> torch.Tensor:
    ch_names = ch_names or [f"S{i + 1}_D{i + 1} hbo" for i in range(len(mids))]
    locs = np.zeros((len(mids), 12))
    locs[:, :3] = mids
    # source and detector ``separation`` apart along x
    locs[:, 3:6] = mids - [separation / 2, 0.0, 0.0]
    locs[:, 6:9] = mids + [separation / 2, 0.0, 0.0]
    ta = types.SimpleNamespace(
        ch_names=ch_names, ch_types=["hbo"] * len(mids), header={"ch_locs": locs}
    )
    info = mne.create_info(["misc"], 10.0, "misc")
    with info._unlock():
        info["dig"] = dig
    raw = types.SimpleNamespace(info=info)
    event = types.SimpleNamespace(
        read=lambda: raw, extra={"study": study}, filepath='{"cls": "Fake"}'
    )
    return extractor._per_recording(event, ta)  # type: ignore[arg-type]


def _dig(trans: np.ndarray, scale: float = 1.0) -> list:
    moved = {
        k: mne.transforms.apply_trans(trans, v) * scale for k, v in FIDUCIALS.items()
    }
    return mne.channels.make_dig_montage(coord_frame="unknown", **moved).dig


def test_mni_and_1005_positions() -> None:
    mni = _colin27()
    # 10-05 positions of colin27_1005 are EEG's coord_frame="mni" ones, on the scalp
    eeg = ns.extractors.ChannelPositions(
        n_spatial_dims=3,
        layout_or_montage_name="colin27_1005",
        coord_frame="mni",
        normalize=None,
    )
    named = eeg._get_montage_positions(None)  # type: ignore[arg-type]
    np.testing.assert_allclose([named[name] for name in NAMES], mni, atol=1e-4)
    assert fnirs_placement.fsaverage_scalp().query(mni)[0].max() < 0.01
    extractor = FnirsChannelFeatures(event_types="Fnirs", frames={"mni": ["Mni2026"]})
    rows = _rows(extractor, "Mni2026", mni)
    assert rows.shape == (len(NAMES), FnirsChannelFeatures.N_FEATURES)
    np.testing.assert_allclose(rows[:, :3].numpy(), mni, atol=1e-6)
    assert (rows[:, 3:] == INVALID).all()  # no region; hbo: an unknown type


def test_head_and_digitized_positions(caplog: pytest.LogCaptureFixture) -> None:
    mni = _colin27()
    head = mne.transforms.apply_trans(np.linalg.inv(fsaverage_head_to_mni()), mni)
    frames = {"head": ["Head2026"], "landmarks": ["Dig2026"]}
    extractor = FnirsChannelFeatures(event_types="Fnirs", frames=frames)
    np.testing.assert_allclose(
        _rows(extractor, "Head2026", head)[:, :3].numpy(), mni, atol=1e-6
    )
    # digitized in a device frame with its fiducials (SNIRF landmarks: 1e6 x too large)
    device = mne.transforms.rotation(0.3, -0.2, 0.5)
    device[:3, 3] = [0.01, -0.02, 0.03]
    stored = mne.transforms.apply_trans(device, head)
    for scale in (1.0, 1e6):
        rows = _rows(extractor, "Dig2026", stored, dig=_dig(device, scale))
        np.testing.assert_allclose(rows[:, :3].numpy(), mni, atol=1e-6)
    # a left-handed frame (x left): the same positions
    mirror = np.diag([-1.0, 1.0, 1.0, 1.0]) @ device
    rows = _rows(
        extractor, "Dig2026", mne.transforms.apply_trans(mirror, head), _dig(mirror)
    )
    np.testing.assert_allclose(rows[:, :3].numpy(), mni, atol=1e-6)
    # no fiducials, or fiducials of another scale than the unit fix knows: no position
    with caplog.at_level(logging.WARNING):
        assert (_rows(extractor, "Dig2026", stored, dig=[])[:, :3] == 0).all()
        odd = _rows(extractor, "Dig2026", stored, dig=_dig(device, 10.0))
        assert (odd[:, :3] == 0).all()
    assert "no nasion" in caplog.text and "times the channel positions" in caplog.text


def test_cortex_positions_move_to_the_scalp_and_wrong_frames_have_none(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mni = _colin27()
    centre = np.array([0.0, -0.02, 0.0])
    inward = (mni - centre) / np.linalg.norm(mni - centre, axis=1, keepdims=True)
    cortex = mni - 0.025 * inward
    frames = {"mni_cortex": ["Cortex2026"], "mni": ["Mni2026"]}
    extractor = FnirsChannelFeatures(event_types="Fnirs", frames=frames)
    rows = _rows(extractor, "Cortex2026", cortex)[:, :3].numpy()
    assert fnirs_placement.fsaverage_scalp().query(rows)[0].max() < 1e-6
    assert np.linalg.norm(rows - mni, axis=1).max() < 0.015
    # 10 cm off the scalp: no position, with a warning
    for study in ("Mni2026", "Cortex2026"):
        with caplog.at_level(logging.WARNING):
            assert (_rows(extractor, study, mni + [0.0, 0.0, 0.1])[:, :3] == 0).all()
    assert caplog.text.count("has no positions") == 2


def test_nemar_montage_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    montage = mne.channels.make_standard_montage("colin27_1005")
    positions = montage.get_positions()["ch_pos"]
    mni = np.array([positions[name] for name in ("C3", "C5", "P4", "P6")])  # ~3 cm

    class Study:
        optodes = {"S1": mni[0], "D1": mni[1], "S2": mni[2], "D2": mni[3]}

        def fsaverage_optodes(self, timeline: dict) -> dict:
            if timeline.get("missing"):
                raise FileNotFoundError("no estimated montage")
            return self.optodes

        def _load_raw(self, timeline: dict) -> None:
            pass

    timeline: dict = {}
    loader = types.SimpleNamespace(method=Study()._load_raw, timeline=timeline)
    monkeypatch.setattr(ns.events.study.SpecialLoader, "from_json", lambda s: loader)
    extractor = FnirsChannelFeatures(
        event_types="Fnirs", frames={"nemar_montage": ["Nemar2026"]}
    )
    names = ["S1_D1 hbo", "S1_D1 hbr", "S2_D2 hbo", "S3_D3 hbo"]  # S3, D3: none
    stored = np.full((4, 3), 0.5)  # ignored: a flat drawing
    rows = _rows(extractor, "Nemar2026", stored, ch_names=names)[:, :3].numpy()
    expected = [(mni[0] + mni[1]) / 2] * 2 + [(mni[2] + mni[3]) / 2, [0.0] * 3]
    np.testing.assert_allclose(rows, expected, atol=1e-6)
    timeline["missing"] = True
    assert not _rows(extractor, "Nemar2026", stored, ch_names=names)[:, :3].any()


def _drawing(shape: tuple[int, int], spacing: float = 0.03) -> np.ndarray:
    """A flat probe drawing: a grid of midpoints ``spacing`` apart (m), z = 0, off the
    origin (a [0, 0, 0] position is unknown)."""
    x, y = np.meshgrid(np.arange(1, shape[0] + 1), np.arange(1, shape[1] + 1))
    x, y = x * spacing, y * spacing
    return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]


def _near(points: np.ndarray, site: str, tolerance: float = 0.01) -> bool:
    """Whether the scalp point nearest the centroid of ``points`` lies within
    ``tolerance`` (m) of the scalp point nearest the 10-05 ``site``."""
    positions = mne.channels.make_standard_montage("colin27_1005").get_positions()
    ends = fnirs_placement.on_scalp(np.array([points.mean(0), positions["ch_pos"][site]]))
    return bool(np.linalg.norm(ends[0] - ends[1]) < tolerance)


def test_placed_drawings_read_back_in_mni() -> None:
    # a flat drawing its study class places (neuralfetch's fnirs_placement), in the
    # head frame of fsaverage: the "head" frame gives its MNI305 placement back
    drawing = _drawing((3, 4))
    locs = np.zeros((len(drawing), 12))
    locs[:, :3], locs[:, 3:6], locs[:, 6:9] = drawing, drawing - 0.015, drawing + 0.015
    keys = [f"S{i + 1}_D{i + 1}" for i in range(len(drawing))]
    placement = fnirs_placement.Placement(anchors=("Cz",))
    mni, _, _ = placement.positions(locs, keys)
    head = mne.transforms.apply_trans(np.linalg.inv(fsaverage_head_to_mni()), mni)
    extractor = FnirsChannelFeatures(event_types="Fnirs", frames={"head": ["Placed2026"]})
    rows = _rows(extractor, "Placed2026", head, separation=0.03)[:, :3].numpy()
    np.testing.assert_allclose(rows, mni, atol=1e-6)
    assert _near(rows, "Cz")
    # every study whose class places its drawing is read in fnirs.yaml's "head" frame
    section, _ = launch.read_device("fnirs", "extended")
    frames = section["tokenizer"]["patchifiers"]["space"]["position_extractor"]["frames"]
    placed = {
        name
        for name, cls in ns.Study.catalog().items()
        if getattr(cls, "FNIRS_PLACEMENT", None) is not None
    }
    assert placed and placed <= set(frames["head"])
    # the placement fields of earlier checkpoints' configs load, and are ignored: a
    # flat drawing gets no position
    earlier = FnirsChannelFeatures(
        event_types="Fnirs",
        frames={"mni_cortex": ["Table2026"]},
        anchors={"Flat2026": ["Cz"]},
        channel_coordinates={"Table2026": {"S1_D1": (44.0, -67.0, 13.0)}},
    )
    for study in ("Flat2026", "Table2026"):
        assert not _rows(earlier, study, drawing, separation=0.03)[:, :3].any()


def test_mni152_cortex_coordinates_move_to_mni305_first() -> None:
    mni = _colin27()
    centre = np.array([0.0, -0.02, 0.0])
    inward = (mni - centre) / np.linalg.norm(mni - centre, axis=1, keepdims=True)
    cortex = mni - 0.025 * inward
    rows = {}
    for frame in ("mni_cortex", "mni152_cortex"):
        extractor = FnirsChannelFeatures(event_types="Fnirs", frames={frame: ["C2026"]})
        rows[frame] = _rows(extractor, "C2026", cortex)[:, :3].numpy()
    expected = fnirs_placement.fsaverage_scalp().data[
        fnirs_placement.fsaverage_scalp().query(fnirs_placement.mni152_to_mni305(cortex))[
            1
        ]
    ]
    np.testing.assert_allclose(rows["mni152_cortex"], expected, atol=1e-6)
    # FreeSurfer's affine: a few mm
    moved = np.linalg.norm(fnirs_placement.mni152_to_mni305(cortex) - cortex, axis=1)
    assert ((0.001 < moved) & (moved < 0.004)).all()
    assert np.linalg.norm(rows["mni152_cortex"] - rows["mni_cortex"], axis=1).max() < 0.01


def test_unknown_channels_and_their_embeddings() -> None:
    mni = _colin27()
    extractor = FnirsChannelFeatures(event_types="Fnirs", frames={"mni": ["Mni2026"]})
    located = _rows(extractor, "Mni2026", mni)[0]
    unknown = _rows(extractor, "Other2026", mni)[0]
    assert unknown[:3].tolist() == [0.0] * 3 and (unknown[3:] == INVALID).all()
    with pytest.raises(ValueError, match="two frames"):
        FnirsChannelFeatures(event_types="Fnirs", frames={"mni": ["A"], "head": ["A"]})
    # a region-only row, as iEEG's ChannelFeatures writes them
    codes = extractor._label_codes("ctx-precentral")  # both hemispheres'
    region = torch.tensor([0.0] * 3 + codes + [INVALID])

    module = ChannelFeatureEmbeddings(unknown_position=True).build(hidden=60)
    nn.init.zeros_(module.type_embed.weight)
    padding = torch.full_like(located, INVALID)
    features = torch.stack([located, region, unknown, padding])[None]
    tokens = NamedTensor(torch.zeros(1, 4, 60), ("batch", "space", "hidden"))
    moved = tokens.like(tokens.tensor, dim_positions={"space": features})
    out = module.add(moved, "space").tensor[0]
    # a located channel: every device's code at its MNI point (+ unknown region)
    shared = ChannelPositionEmbeddings().build(hidden=60)
    point = NamedTensor(
        tokens.tensor[:, :1], tokens.dims, {"space": located[None, None, :3]}
    )
    unknown_region = module.region_embed.weight[-1]
    torch.testing.assert_close(
        out[0], shared.add(point, "space").tensor[0, 0] + unknown_region
    )
    # region and unknown channels: the shared learned code (unknown_position of
    # ChannelPositionEmbeddings), plus the region's (or unknown)
    learned = module.positions.unknown
    assert learned is not None
    region_code = module.region_embed.weight[codes].mean(0)
    torch.testing.assert_close(out[1], learned + region_code)
    torch.testing.assert_close(out[2], learned + unknown_region)
    torch.testing.assert_close(out[3], unknown_region)  # padding: no position code
    # off by default
    assert ChannelFeatureEmbeddings().build(hidden=60).positions.unknown is None


@pytest.mark.parametrize("pairs_per_patch", [1, 2])
def test_pairs_group_and_sample_on_the_xyz_of_feature_rows(pairs_per_patch: int) -> None:
    patchifier = SourceDetectorPairs(
        dim=1, pairs_per_patch=pairs_per_patch, num_sampled_patches=2, pos_embed=None
    )
    xyz = torch.rand(1, 6, 3, generator=torch.Generator().manual_seed(0))
    codes = torch.tensor([[[90.0], [3.0], [60.0], [1.0], [30.0], [7.0]]])  # per pair
    rows = {}
    for name, pairs in (("xyz", xyz), ("features", torch.cat([xyz, codes], -1))):
        positions = pairs.repeat_interleave(2, dim=1)  # HbO, HbR of each pair
        indices = patchifier.patch_indices(12, positions)
        rows[name] = (indices, patchifier._sampled_rows(indices, positions, 1, False))
    assert all(torch.equal(a, b) for a, b in zip(rows["xyz"], rows["features"]))


def test_the_final_encoder_reads_the_rows_in_pretraining_and_neuralbench() -> None:
    config = launch.build_config(["fnirs"], "base", "tiny")
    space = config["brain_model_config"]["tokenizers"]["fnirs"]["patchifiers"]["space"]
    brain = copy.deepcopy(config["brain_model_config"])
    tiny = {"depth": 1, "heads": 2, "pos_embed": "none"}
    brain.update(encoder_dim=32, encoder=tiny, decoder_dim=32, decoder=tiny)
    n_pairs, n_samples = 8, 150  # 30 s at 5 Hz
    spec = FeatureSpec(
        kind="continuous",
        in_dim=2 * n_pairs,
        static=False,
        shape=(2 * n_pairs, n_samples),
        frequency=5.0,
    )
    module = PretrainedModel(**brain).build(feature_specs={"fnirs": spec}).eval()
    extractor = FnirsChannelFeatures(event_types="Fnirs")
    located = torch.cat(
        [torch.from_numpy(_colin27()[:4]).float(), torch.full((4, 3), INVALID)], 1
    )
    region = torch.tensor(
        [0.0] * 3 + extractor._label_codes("ctx-precentral") + [INVALID]
    )
    unknown = torch.tensor([0.0] * 3 + [INVALID] * 3)
    rows = torch.cat([located, region.expand(2, -1), unknown.expand(2, -1)])
    rows = rows.repeat_interleave(2, dim=0).expand(2, -1, -1)  # HbO, HbR of each pair
    data = {
        "fnirs": torch.randn(2, 2 * n_pairs, n_samples),
        "fnirs_space_positions": rows,
    }
    outputs = module(
        types.SimpleNamespace(data=data), masking=module.config.validation_masking
    )
    assert "fnirs" in outputs
    # downstream: the encoder's extractor, every pair read (the unknown ones too)
    encoder = wrap_encoder(module, device="fnirs")
    assert encoder(data["fnirs"], rows).shape[1] == 15 * n_pairs
    # downstream: the model YAML places the pairs as pretraining does
    from neuralbench.registry import load_model_config

    downstream = load_model_config("universal_brain_fnirs")["data"]["channel_positions"]
    assert (
        FnirsChannelFeatures(**downstream).frames
        == FnirsChannelFeatures(**space["position_extractor"]).frames
    )
