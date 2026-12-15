# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import math
import typing as tp
from pathlib import Path

import mne
import neuralset as ns
import neuraltrain.utils
import pytest
import requests
import torch
import yaml
from neuralset.extractors import ChannelPositions
from neuralset.extractors.hf import HuggingFaceMixin
from neuraltrain.pretrain.main import PretrainingExperiment
from neuraltrain.pretrain.named import NamedTensor

from . import config_utils, launch, neuralbench_holdout

STIM = "-stim_fused_20hz_shared"  # default stimulus run-name suffix


@pytest.fixture(autouse=True)
def no_hf_snapshot_download() -> tp.Iterator[None]:
    with HuggingFaceMixin.no_snapshot_download():
        yield


@pytest.mark.parametrize(
    "devices,dataset,stim",
    [
        (["eeg"], "extended", None),
        (["meg"], "extended", "fused"),
        (["ieeg"], "extended", "fused"),
        (["fmri"], "extended", "separate"),
        (["eeg", "meg", "ieeg", "fmri"], "base", "fused"),
    ],
)
def test_build(devices: list[str], dataset: str, stim: str | None) -> None:
    config = launch.build_config(devices, dataset, "tiny", stim)
    PretrainingExperiment(**config)
    brain = config["brain_model_config"]
    # default: the neuro decoder
    assert not brain.get("decoders")
    assert config["monitor"] == "val/neuro_loss"
    assert list(config["brain_model_config"]["tokenizers"])[: len(devices)] == devices
    for device in {"eeg", "meg", "ieeg"} & set(devices):
        assert brain["tokenizers"][device]["input_proj"] == {"name": "ConvStackPatchCnn"}
    if stim:  # separate: the neuro decoder at 1 layer
        separate = launch.build_config(
            devices, dataset, "tiny", stim, stim_decoder="separate"
        )
        stim_modalities = {"fused": ["stim"], "separate": ["text", "audio", "image"]}
        decoders = separate["brain_model_config"]["decoders"]
        assert list(decoders) == stim_modalities[stim]
        for decoder in decoders.values():
            assert decoder == {**brain["decoder"], "depth": 1}


def test_model_sizes() -> None:
    sizes = launch.model_sizes()
    assert list(sizes) == ["xtiny", "tiny", "small", "base", "large", "huge"]
    for size in sizes.values():
        width = size["brain_model_config.encoder_dim"]
        heads = size["brain_model_config.encoder.heads"]
        assert width // heads in (64, 80) and width % heads == 0
        assert size["brain_model_config.decoder_dim"] * 2 == width
        assert size["brain_model_config.decoder.heads"] == heads
        assert size["data.batch_size"] * size["infra.gpus_per_node"] == 1024
        lr = size["optim.optimizer.lr"]
        assert size["optim.scheduler.kwargs.max_lr"] == lr
        assert math.isclose(lr * width, 2e-4 * 768)  # lr inversely proportional to width


def test_joint_run() -> None:
    single = launch.build_config(["eeg"], size="base")
    joint = launch.build_config(["meg", "eeg", "ieeg"], size="base")
    assert joint["wandb_config"]["name"] == "eeg+meg+ieeg-base-base"
    # the size's batch, steps, lr and GPUs
    for key in ("infra", "optim", "accumulate_grad_batches"):
        assert joint.get(key) == single.get(key)
    assert joint["data"]["batch_size"] == single["data"]["batch_size"]
    sampling = dict(joint["data"]["sampling"])
    assert set(sampling.pop("subsets")) == {"eeg", "meg", "ieeg"}
    assert sampling == single["data"]["sampling"]
    assert joint["data"]["segmenter"] == single["data"]["segmenter"]
    masks = joint["brain_model_config"]["train_masking"]["masks"]
    assert [mask["modality"] for mask in masks] == ["eeg", "meg", "ieeg"]
    # every tokenizer on one clock
    clocks = {
        str(tokenizer["patchifiers"]["time"]["pos_embed"])
        for name in ("eeg", "fmri")
        for tokenizer in [
            launch.build_config([name], stim="fused")["brain_model_config"]["tokenizers"]
        ]
        for tokenizer in tokenizer.values()
    }
    assert len(clocks) == 1


def test_grids() -> None:
    uids = {}
    epochs = {
        "scaling": {"every_n_epochs": 5},
        "wsd": {"every_n_epochs": 10, "weights_only": False},
    }
    for name in launch.grids():
        for config in launch.grid_configs(name):
            exp = PretrainingExperiment(**config)
            callbacks = {c.pop("name"): c for c in config["callbacks"]}
            assert callbacks.get("EpochCheckpoint") == epochs.get(name)
            assert callbacks["StepCheckpoint"]["every_n_steps"] == 1500
            assert config["patience"] is None
            uids.setdefault(name, set()).add(exp.infra.uid())
    scaling = launch.grid_configs("scaling")
    assert [c["wandb_config"]["name"] for c in scaling] == [
        f"eeg+meg+ieeg+fmri+fnirs-extended_balanced-{s}-stim_fused_20hz_shared"
        for s in ("xtiny", "tiny", "small", "base", "large")
    ]
    placements = {
        (c["infra"]["nodes"], c["infra"]["gpus_per_node"], c["data"]["batch_size"])
        + (c.get("accumulate_grad_batches", 1),)
        for c in scaling
    }
    assert placements == {(1, 8, 128, 1)}
    # each grid in its own W&B group
    assert sorted(launch.grids()) == ["ablations", "scaling", "wsd"]
    for name in launch.grids():
        groups = {c["wandb_config"]["group"] for c in launch.grid_configs(name)}
        assert groups == {name}
    ablations = [c["wandb_config"]["name"] for c in launch.grid_configs("ablations")]
    devices = ("eeg", "meg", "ieeg", "fmri", "fnirs")
    extended = "eeg+meg+ieeg+fmri+fnirs-extended_balanced-base"
    singles = [f"{d}-extended_balanced-base{STIM}" for d in devices]
    assert ablations == [extended, *singles]
    for config in launch.grid_configs("ablations"):
        infra, data = config["infra"], config["data"]
        batch = infra["nodes"] * infra["gpus_per_node"] * data["batch_size"]
        assert data["sampling"]["train_samples"] == 3000 * batch, batch


def test_callbacks_by_name() -> None:
    overrides = {
        "callbacks.ReconstructionMonitor.modality": "meg",
        "callbacks.StepCheckpoint": {"every_n_steps": 10},
    }
    callbacks = launch.build_config(["eeg", "meg"], overrides=overrides)["callbacks"]
    assert callbacks == [
        {"name": "ReconstructionMonitor", "modality": "meg"},
        {"name": "StepCheckpoint", "every_n_steps": 10},
    ]


def test_wsd_cooldown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (config,) = launch.grid_configs("wsd")
    name = config["wandb_config"]["name"]
    assert name == f"eeg+meg+ieeg+fmri+fnirs-extended_balanced-large{STIM}"
    assert config["optim"]["scheduler"] == {
        "name": "WarmupStableDecay",
        "warmup_steps": 9000,
        "div_factor": 20.0,
    }
    assert config["n_epochs"] == 150
    sampling = config["data"]["sampling"]
    assert set(sampling["subset_weights"]) == set(sampling["subsets"])
    checkpoint = tmp_path / "epoch=099.ckpt"
    torch.save({"epoch": 99, "global_step": 300_000}, checkpoint)
    with pytest.raises(ValueError, match="weights only"):
        launch.cooldown(config, checkpoint, 20)
    torch.save({"epoch": 99, "global_step": 300_000, "optimizer_states": []}, checkpoint)
    args = ["--grid", "wsd", "--cooldown", str(checkpoint), "--cooldown-epochs", "20"]
    (branch,) = launch.main([*args, "--print"])
    PretrainingExperiment(**branch)
    assert branch["n_epochs"] == 120
    assert branch["optim"]["scheduler"]["decay_start"] == 300_000
    assert branch["wandb_config"]["name"] == f"{name}-cooldown100+20"
    folder = tmp_path / "run"
    monkeypatch.setattr(
        neuraltrain.utils,
        "run_grid",
        lambda *_, dry_run, **__: [{"infra": {"folder": str(folder)}}] if dry_run else [],
    )
    launch.launch(branch, resume_from=checkpoint)
    assert (folder / "last.ckpt").read_bytes() == checkpoint.read_bytes()
    with pytest.raises(FileExistsError):
        launch.launch(branch, resume_from=checkpoint)


def _run_folder(config: dict[str, tp.Any]) -> Path:
    return Path("/runs") / config["wandb_config"]["name"]


def test_evaluate(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(
        launch.subprocess, "run", lambda command, check: calls.append(command)
    )
    monkeypatch.setattr(launch, "run_folder", _run_folder)
    launch.evaluate(launch.grid_configs("ablations"))
    assert all(c[: len(launch.NEURALBENCH)] == list(launch.NEURALBENCH) for c in calls)
    args = [c[len(launch.NEURALBENCH) :] for c in calls]
    single = f"ieeg-extended_balanced-base{STIM}"
    assert ["ieeg", "lite", "-m", "universal_brain_ieeg"] in [a[:4] for a in args]
    assert [a[-2:] for a in args if a[0] == "ieeg"] == [
        ["--checkpoint", "/runs/eeg+meg+ieeg+fmri+fnirs-extended_balanced-base"],
        ["--checkpoint", f"/runs/{single}"],
    ]
    wrappers = args[0][args[0].index("-w") + 1 : args[0].index("--checkpoint")]
    assert wrappers == list(launch.NEURALBENCH_WRAPPERS)


def test_queue_evaluations(monkeypatch: pytest.MonkeyPatch) -> None:
    queued: dict[str, tuple[set[str], list[str]]] = {}
    monkeypatch.setattr(
        launch,
        "schedule",
        lambda after, command, name: queued.update({name: (after, command)}),
    )
    monkeypatch.setattr(launch, "run_folder", _run_folder)
    joint = "eeg+meg+ieeg+fmri+fnirs-extended_balanced-base"
    eeg, fmri = (f"{d}-extended_balanced-base{STIM}" for d in ("eeg", "fmri"))
    jobs = {joint: {"1"}, eeg: {"2"}, fmri: set()}
    launch.queue_evaluations(launch.grid_configs("ablations"), jobs)
    # one job per run and device, after its training
    assert len(queued) == 5 + 5  # joint run: 5, alone: 1 each
    after, command = queued[f"neuralbench_ablations_{joint}_eeg"]
    assert after == {"1"} and command[-1] == f"/runs/{joint}"
    assert queued[f"neuralbench_ablations_{eeg}_eeg"][0] == {"2"}
    assert queued[f"neuralbench_ablations_{fmri}_fmri"][0] == set()


def test_balance_datasets() -> None:
    config = launch.build_config(["eeg", "ieeg"], "extended")
    assert config["wandb_config"]["name"] == "eeg+ieeg-extended_balanced-base"
    subsets = config["data"]["sampling"]["subsets"]
    assert set(subsets) == {"eeg/base", "eeg/extended", "ieeg/base", "ieeg/extended"}
    assert "Gifford2022Large" in subsets["eeg/base"]
    assert "Obeid2016Tueg" in subsets["eeg/extended"]
    assert "Peterson2022Ajile12" in subsets["ieeg/extended"]
    PretrainingExperiment(**config)
    natural = launch.build_config(["eeg", "ieeg"], "extended", balance_datasets=False)
    assert natural["wandb_config"]["name"] == "eeg+ieeg-extended-base"
    assert set(natural["data"]["sampling"]["subsets"]) == {"eeg", "ieeg"}
    assert "subsets" not in launch.build_config(["eeg"])["data"]["sampling"]


def test_fmri_mse_targets() -> None:
    fmri = launch.build_config(["fmri"])["brain_model_config"]["tokenizers"]["fmri"]
    assert fmri["loss"] == {"name": "MSELoss"} and "quantizer" not in fmri
    assert fmri["output_proj"] == {"name": "PatchLayers", "dim": "space"}
    assert fmri["input_proj"] == {
        **fmri["output_proj"],
        "rank": 64,
        "shared_stage": "second",
    }


def test_fmri_fslr() -> None:
    config = launch.build_config(["fmri"], "extended")
    space = config["brain_model_config"]["tokenizers"]["fmri"]["patchifiers"]["space"]
    assert space["name"] == "FsLRPatches"
    chains = config["data"]["study"]["steps"]
    studies = [chain["steps"]["study"]["name"] for chain in chains.values()]
    assert {"Chang2019Bold5000", "Li2022Petit", "Poldrack2016Phenome"} <= set(studies)
    assert studies.count("Li2022Petit") == 1
    cores = {"Allen2022MassiveRaw", "VanEssen2012HumanRest", "Sachs2025Emotions"}
    assert not cores & set(studies)  # NeuralBench's primary datasets stay out
    base = launch.build_config(["fmri"], "base")["data"]["study"]["steps"].values()
    base_studies = {chain["steps"]["study"]["name"] for chain in base}
    assert {"Li2022Petit", "Chang2019Bold5000"} <= base_studies
    assert "Poldrack2016Phenome" not in base_studies  # no stimuli: extended only
    ucla = chains["fmri_ucla_cnp"]["steps"]
    assert "mark_participants" in ucla  # its NB-fMRI datasets' test participants


def test_fmri_patches() -> None:
    config = launch.build_config(["eeg", "fmri"], "base")
    fmri = config["brain_model_config"]["tokenizers"]["fmri"]
    assert fmri["patchifiers"]["space"]["grid"] == "glasser"
    assert fmri["patchifiers"]["space"]["subcortex"]
    assert fmri["extractor"]["projection"]["selected_rois"] == ["cortex", "subcortical"]
    assert config["wandb_config"]["name"] == "eeg+fmri-base-base"
    config = launch.build_config(["fmri"], "base", fmri_patches="fslr")
    fmri = config["brain_model_config"]["tokenizers"]["fmri"]
    space = fmri["patchifiers"]["space"]
    assert space["grid"] == "fsLR_f3" and "subcortex" not in space
    assert fmri["extractor"]["projection"] == {
        "name": "CiftiProjector",
        "selected_rois": ["cortex"],
    }
    with pytest.raises(ValueError, match="needs fmri"):
        launch.build_config(["eeg"], "base", fmri_patches="fslr")


def test_strict_holdout() -> None:
    for device in launch.DEVICES:
        config = launch.build_config([device], "extended")
        assert config["data"]["segmenter"]["trigger_query"] == "(type == 'PretrainSpan')"
        chains = config["data"]["study"]["steps"]
        assert all("PretrainSpans" in str(chain) for chain in chains.values())
        assert "'type_column': 'pretrain_device'" in str(chains)
        if device in (
            "eeg",
            "meg",
            "fmri",
        ):  # their studies with NeuralBench test stimuli
            assert "'holdout_valid': True" in str(chains), device


def test_extended_corpora() -> None:
    def name(step: dict) -> str:
        return step["steps"]["study"]["name"] if step["name"] == "Chain" else step["name"]

    ieeg = launch.build_config(["ieeg"], "extended")["data"]["study"]["steps"]
    studies = ieeg["ieeg_studies"]["steps"]["studies"]["steps"]
    ieeg_names = [name(s) for s in studies.values()]
    assert len(ieeg_names) == len(set(ieeg_names))
    assert "Peterson2022Ajile12" in ieeg_names
    eeg = launch.build_config(["eeg"], "extended")["data"]["study"]["steps"]
    names = [name(s) for s in eeg.values()]
    assert len(names) == len(set(names))


def test_exclusions_name_studies_of_their_device() -> None:
    for path in sorted((launch.FOLDER / "exclusions").glob("*.yaml")):
        config = config_utils.read_yaml(launch.FOLDER / path.name)
        layers = [layer for layer in config["datasets"].values() if layer is not None]
        names = launch._node_names(config_utils.merge(*layers)["studies"])
        entries = config_utils.read_yaml(path)
        assert entries and not set(entries) - names, sorted(set(entries) - names)
        for items in entries.values():
            launch.exclusion_query(items)  # each: a reason and one way to select


def test_exclusions() -> None:
    queries = {
        "A": launch.exclusion_query(
            [
                {"reason": "duplicate", "query": "subject == 'A/1'"},
                {"reason": "flat", "timelines": ["A:subject=2"]},
            ]
        ),
        "B": launch.exclusion_query([{"reason": "broken", "all": True}]),
    }
    chain = {
        "name": "Chain",
        "steps": {"study": {"name": "A", "query": "split == 'test'"}, "split": {}},
    }
    found: set[str] = set()
    kept = launch._exclude(chain, queries, found)
    assert kept is not None
    assert kept["steps"]["study"]["query"] == (
        "(split == 'test') and not ((subject == 'A/1') or (timeline in ['A:subject=2']))"
    )
    concat = {"name": "ConcatSteps", "steps": {"a": chain, "b": {"name": "B"}}}
    kept = launch._exclude(concat, queries, found)
    assert kept is not None and list(kept["steps"]) == ["a"]
    assert launch._exclude({"name": "B"}, queries, found) is None
    assert found == {"A", "B"}
    with pytest.raises(ValueError, match="reason"):
        launch.exclusion_query([{"query": "subject == 'A/1'"}])
    with pytest.raises(ValueError, match="one of"):
        launch.exclusion_query([{"reason": "r", "query": "q", "timelines": []}])
    name = launch.run_name(["eeg"], "extended", "base", None, exclusions=True)
    assert name == "eeg-extended-base-excl"


def test_hcp_family_groups() -> None:
    meg = launch.build_config(["meg"], "extended")["data"]["study"]["steps"]
    for key in ("meg_hcpwm", "meg_hcpstorymath"):
        marks = [
            step
            for step in meg[key]["steps"].values()
            if step.get("name") == "MarkSiblingTest"
            and step.get("study") == "VanEssen2012HumanRest"
        ]
        # HCP-YA's fMRI test participants: whole family groups
        assert marks and "family_group" in marks[0]["steps"]["split"]["test_split_query"]


def test_cross_device_holdouts() -> None:
    def siblings(chain: dict, participants: bool = True) -> dict[str, dict]:
        steps = chain["steps"].values()
        return {
            s["study"]: s
            for s in steps
            if s["name"] == "MarkSiblingTest"
            and s.get("participants", True) == participants
        }

    eeg = launch.build_config(["eeg"])["data"]["study"]["steps"]
    # NOD: in no corpus (image's primary dataset on EEG, MEG and fMRI)
    for dataset in launch.DATASETS:
        chains = launch.build_config(["eeg"], dataset)["data"]["study"]["steps"]
        assert "Zhang2025LargeEeg" not in launch.study_names(chains), dataset
    meg = launch.build_config(["meg"], "extended")["data"]["study"]["steps"]
    # THINGS-EEG2's and CNeuroMod-THINGS's test images: no primary dataset's, not held out
    assert not siblings(eeg["eeg_thingseeg1"], participants=False)
    # HCP-YA's fMRI test participants, the same family groups in every task
    assert "VanEssen2012HumanRest" in siblings(meg["meg_hcpwm"])
    # Shin2017 hBCI: its fNIRS study (mental_arithmetic's primary dataset) is in no fNIRS
    # set; the EEG studies hold out its test participants
    for dataset in launch.DATASETS:
        fnirs = launch.build_config(["fnirs"], dataset)["data"]["study"]["steps"]
        assert "Shin2017OpenFnirs" not in launch.study_names(fnirs), dataset
    eeg_extended = launch.build_config(["eeg"], "extended")["data"]["study"]["steps"]
    # Hinss2021Open holds out the test participants of its sibling Hinss2023Open
    assert set(siblings(eeg_extended["eeg_hinss2021open"])) == {"Hinss2023Open"}
    shin = siblings(eeg_extended["eeg_shin2017opena"])
    assert set(shin) == {"Shin2017OpenFnirs"} and shin["Shin2017OpenFnirs"]["numeric_ids"]
    # primary datasets only: motor_imagery's _shin2017 tests a session within participants
    assert {s["steps"]["split"]["name"] for s in shin.values()} == {"SklearnSplit"}


def test_stim_frequency_and_decoder() -> None:
    default = launch.build_config(["meg"], stim="fused")
    slow = launch.build_config(
        ["meg"], stim="fused", stim_frequency=2.0, stim_decoder="separate"
    )
    own = launch.build_config(["meg"], stim="fused", stim_decoder="separate")
    # names: the rate, and the decoder when shared
    names = [c["wandb_config"]["name"] for c in (default, slow, own)]
    assert names == [
        "meg-base-base-stim_fused_20hz_shared",
        "meg-base-base-stim_fused_2hz",
        "meg-base-base-stim_fused_20hz",
    ]
    for config, rate in ((default, 20.0), (slow, 2.0), (own, 20.0)):
        extractors = config["brain_model_config"]["tokenizers"]["stim"]["extractor"]
        assert {e["frequency"] for e in extractors["extractors"]} == {rate}
        assert config["monitor"] == "val/neuro_loss"
        PretrainingExperiment(**config)
    # the neuro decoder (4 layers) or own 1-layer decoders
    assert not default["brain_model_config"].get("decoders")
    assert default["brain_model_config"]["decoder"]["depth"] == 4
    assert slow["brain_model_config"]["decoders"]["stim"]["depth"] == 1
    shallow = launch.build_config(["meg"], stim="fused", decoder_depth=1)
    assert shallow["wandb_config"]["name"] == "meg-base-base-stim_fused_20hz_shared-dec1"
    assert shallow["brain_model_config"]["decoder"]["depth"] == 1
    variants = [
        {},
        {"stim": "fused", "stim_frequency": 20.0, "stim_decoder": "separate"},
        {"stim": "fused"},
        {"stim": "fused", "decoder_depth": 1},
    ]
    names = [launch.build_config(["meg"], **v)["wandb_config"]["name"] for v in variants]
    assert len(set(names)) == len(names) == 4  # NeuralBench finds runs by name
    with pytest.raises(ValueError, match="needs stim"):
        launch.build_config(["meg"], stim_frequency=20.0)


def test_highgamma() -> None:
    plain = launch.build_config(["ieeg"], stim="fused", size="xtiny")
    config = launch.build_config(["ieeg"], stim="fused", size="xtiny", highgamma=True)
    assert config["wandb_config"]["name"] == f"ieeg-base-xtiny{STIM}-highgamma"
    brain = config["brain_model_config"]
    assert list(brain["tokenizers"]) == ["ieeg", "ieeg_highgamma", "stim"]
    assert brain["tied_modalities"] == [["ieeg", "ieeg_highgamma"]]
    ieeg, highgamma = brain["tokenizers"]["ieeg"], brain["tokenizers"]["ieeg_highgamma"]
    halved = {"patchifiers": {"space": {"num_sampled_patches": 64 // 2}}}
    assert ieeg == config_utils.merge(
        plain["brain_model_config"]["tokenizers"]["ieeg"], halved
    )
    extractor = highgamma["extractor"]
    assert (extractor["frequency"], extractor["filter"]) == (50.0, [70.0, 150.0])
    assert highgamma["patchifiers"]["time"]["patch_size"] == 25  # 0.5 s, as ieeg's
    assert highgamma["patchifiers"]["space"] == ieeg["patchifiers"]["space"]
    masks = brain["train_masking"]["masks"]
    assert [m["modality"] for m in masks] == ["ieeg", "ieeg_highgamma", "stim"]
    assert {**masks[1], "modality": "ieeg"} == masks[0]
    PretrainingExperiment(**config)
    assert "tied" not in config["data"]["segmenter"]  # one device: no DeviceSegmenter
    joint = launch.build_config(["ieeg", "fnirs"], size="xtiny", highgamma=True)
    assert joint["data"]["segmenter"]["tied"] == {"ieeg_highgamma": "ieeg"}
    assert PretrainingExperiment(**joint).data.segmenter.tied == {
        "ieeg_highgamma": "ieeg"
    }
    with pytest.raises(ValueError, match="needs a device with a highgamma block"):
        launch.build_config(["meg"], highgamma=True)


@pytest.mark.parametrize("stim", ["fused", "separate"])
def test_one_clock(stim: str) -> None:
    devices = [d for d in launch.DEVICES if d != "fnirs"]
    config = launch.build_config(devices, "extended", "tiny", stim)
    clock = config_utils.read_yaml(launch.FOLDER / "defaults.yaml")[
        "positional_embeddings"
    ]
    tokenizers = config["brain_model_config"]["tokenizers"]
    assert len(tokenizers) == len(devices) + (1 if stim == "fused" else 3)
    for name, tokenizer in tokenizers.items():
        assert tokenizer["patchifiers"]["time"]["pos_embed"] == clock["time"], name
    # all five devices (fNIRS's 30 s windows fit in a stim-less joint run)
    joint = launch.build_config(list(launch.DEVICES), "base", "tiny")
    tokenizers = joint["brain_model_config"]["tokenizers"]
    assert list(tokenizers) == list(launch.DEVICES)
    for name, tokenizer in tokenizers.items():
        assert tokenizer["patchifiers"]["time"]["pos_embed"] == clock["time"], name
    # the same second is neural time: the haemodynamic devices read theirs 5 s later
    offsets = {
        name: tok["extractor"].get("offset", 0.0) for name, tok in tokenizers.items()
    }
    assert offsets == {"eeg": 0.0, "meg": 0.0, "ieeg": 0.0, "fmri": 5.0, "fnirs": 5.0}
    with pytest.raises(ValueError, match="shared clock"):
        launch.share_positional_embeddings(
            {"patchifiers": {"time": {"pos_embed": {"name": "TimeInSeconds"}}}}, clock
        )


def test_equal_codes_at_equal_points() -> None:
    try:
        mne.datasets.fetch_fsaverage(verbose=False)  # DKT region codes read it
    except requests.HTTPError as err:
        if err.response is None or err.response.status_code < 500:
            raise
        pytest.skip(f"fsaverage download: {err}")  # server side, e.g. OSF maintenance
    devices = list(launch.DEVICES)
    config = launch.build_config(devices, "base", "tiny")
    tokenizers = PretrainingExperiment(**config).brain_model_config.tokenizers
    # Cz, the left hippocampus and the right occipital pole (MNI305, meters)
    points = torch.tensor(
        [[[0.0004, -0.0092, 0.1002], [-0.026, -0.022, -0.014], [0.02, -0.1, 0.01]]]
    )
    codes = {}
    for device in devices:
        space = tokenizers[device].patchifiers["space"]
        extractor, factor = space.position_extractor, 1.0
        if device == "fmri":  # fs_LR patch centroids (meters), from the patchifier
            assert extractor is None and type(space).__name__ == "FsLRPatches"
        else:
            assert isinstance(extractor, ChannelPositions)
            assert extractor.normalize is None, device
            factor = extractor.factor
            if device != "ieeg":  # iEEG studies deposit their contacts in MNI
                assert extractor.coord_frame == "mni", device
        assert space.pos_embed is not None
        module = space.pos_embed.build(hidden=60)
        module = getattr(module, "positions", module)  # the position term only
        assert module.unknown is not None, device  # an unknown position's own code
        tokens = NamedTensor(torch.zeros(1, 3, 60), ("batch", "space", "hidden"))
        moved = tokens.like(tokens.tensor, dim_positions={"space": points * factor})
        codes[device] = module.add(moved, "space").tensor
    for device, code in codes.items():
        torch.testing.assert_close(code, codes["fmri"], msg=device)


def test_openneuro_fmri_studies_leave_out_the_primary_datasets(tmp_path) -> None:
    path = tmp_path / "studies.yaml"
    names = "Gong2023Large"  # NOD: a primary dataset
    path.write_text(
        f"studies: !openneuro_fmri_studies {{names: [{names}]}}\n", encoding="utf8"
    )
    with pytest.raises(ValueError, match="Gong2023Large have"):
        config_utils.read_yaml(path)


def test_fnirs_run() -> None:
    config = launch.build_config(["fnirs"], "base", "tiny")
    PretrainingExperiment(**config)
    segmenter = config["data"]["segmenter"]
    assert (segmenter["duration"], segmenter["stride"]) == (16.0, 16.0)
    tokenizer = config["brain_model_config"]["tokenizers"]["fnirs"]
    space = tokenizer["patchifiers"]["space"]
    assert space["name"] == "SourceDetectorPairs" and "num_channels" not in space
    assert tokenizer["input_proj"] == {"name": "Mlp"}
    brain = config["brain_model_config"]
    assert brain["train_masking"] == {
        "name": "RandomMask",
        "mask_ratio": 0.75,
        "exact_ratio": True,
        "modality": "fnirs",
    }
    assert brain["decoder"]["depth"] == 1
    assert config["wandb_config"]["name"] == "fnirs-base-tiny"
    # --decoder-depth still wins
    deeper = launch.build_config(["fnirs"], "base", "tiny", decoder_depth=2)
    assert deeper["brain_model_config"]["decoder"]["depth"] == 2
    # what the extractor reads: 5 s after each window's start (the haemodynamic delay)
    assert tokenizer["extractor"]["offset"] == 5.0
    assert tokenizer["extractor"]["distance_threshold"] == 0.015  # short separations


def test_joint_run_with_fnirs() -> None:
    config = launch.build_config(["eeg", "meg", "ieeg", "fnirs"], "base", "tiny")
    experiment = PretrainingExperiment(**config)
    segmenter = config["data"]["segmenter"]
    # the others' 8 s windows; fNIRS spans cut into 16 s ones, none overlapping
    assert (segmenter["duration"], segmenter["stride"]) == (8.0, 8.0)
    assert segmenter["name"] == "DeviceSegmenter"
    windows = {"eeg": (8, 8), "meg": (8, 8), "ieeg": (8, 8), "fnirs": (16, 16)}
    assert experiment.data.segmenter.windows == windows
    brain = config["brain_model_config"]
    stim = launch.build_config(["eeg", "fnirs"], "base", "tiny", stim="fused")
    PretrainingExperiment(**stim)
    tokenizer = stim["brain_model_config"]["tokenizers"]["stim"]
    assert tokenizer["extractor"]["batch_transform"] == {"name": "Padding"}
    assert tokenizer["patchifiers"]["time"]["position_extractor"] == {
        "name": "SampleTimes",
        "frequency": 20.0,
        "allow_missing": True,
    }
    plain = launch.build_config(["eeg", "meg"], "base", "tiny", stim="fused")
    plain_stim = plain["brain_model_config"]["tokenizers"]["stim"]
    assert "batch_transform" not in plain_stim["extractor"]
    masks = {mask["modality"]: mask for mask in brain["train_masking"]["masks"]}
    assert masks["fnirs"] == {**masks["eeg"], "modality": "fnirs"}
    # the shared decoder keeps the size's depth
    tiny = launch.build_config(["eeg"], "base", "tiny")["brain_model_config"]
    assert brain["decoder"]["depth"] == tiny["decoder"]["depth"] != 1
    devices = set(config["data"]["sampling"]["subsets"])
    assert devices == {"eeg", "meg", "ieeg", "fnirs"}
    assert config["wandb_config"]["name"] == "eeg+meg+ieeg+fnirs-base-tiny"
    deeper = launch.build_config(["eeg", "fnirs"], "base", "tiny", decoder_depth=1)
    assert deeper["brain_model_config"]["decoder"]["depth"] == 1
    # the fNIRS chains are those of an fNIRS run
    alone = launch.build_config(["fnirs"], "base", "tiny")["data"]["study"]["steps"]
    steps = config["data"]["study"]["steps"]
    assert {k: v for k, v in steps.items() if k.startswith("fnirs_")} == alone


def _core_and_secondary(device: str) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    """``(primary study -> its tasks, task -> its secondary studies)`` of NeuralBench."""
    from neuralbench import registry

    core: dict[str, list[str]] = {}
    for task, study in neuralbench_holdout.neuralbench_datasets(device):
        core.setdefault(study, []).append(task)
    secondary = {
        task: {name for name, _ in registry._task_datasets(device, task)[1:]}
        for task in registry.TASKS[device]
    }
    return core, secondary


def _held_out_before_split(chain: dict) -> bool:
    keys = list(chain["steps"])
    marks = [i for i, key in enumerate(keys) if key.startswith("mark_")]
    return bool(marks) and max(marks) < keys.index("split")


def test_fnirs_corpora_without_the_core_studies() -> None:
    core, secondary = _core_and_secondary("fnirs")
    for dataset in launch.DATASETS:
        chains = launch.build_config(["fnirs"], dataset, "tiny")["data"]["study"]["steps"]
        by_name = {chain["steps"]["study"]["name"]: chain for chain in chains.values()}
        # NeuralBench-fNIRS's primary datasets stay out, but a study with stimuli whose
        # NeuralBench test data are marked (held out)
        assert by_name, dataset
        for name in set(by_name) & set(core):
            marked = any(key.startswith("mark_") for key in by_name[name]["steps"])
            assert marked, (dataset, name)
        kept = set(by_name) & set().union(*secondary.values())
        held = sorted(name for name in kept if _held_out_before_split(by_name[name]))
        assert not held, f"secondaries held out: {held}"


def test_fnirs_one_set() -> None:
    # no extended set: the extended corpus is the base one
    base = launch.build_config(["fnirs"], "base", "tiny", stim="fused")
    extended = launch.build_config(["fnirs"], "extended", "tiny", stim="fused")
    assert extended["data"]["study"]["steps"] == base["data"]["study"]["steps"]
    assert set(extended["data"]["sampling"]["subsets"]) == {"fnirs/base"}
    assert "subset_weights" not in extended["data"]["sampling"]
    joint = launch.build_config(["eeg", "fnirs"], "base", "tiny")["data"]["sampling"]
    assert "subset_weights" not in joint


def test_eeg_extended_without_the_core_datasets_with_a_secondary() -> None:
    config = launch.build_config(["eeg"], "extended", "tiny")
    chains = config["data"]["study"]["steps"]
    by_name = {chain["steps"]["study"]["name"]: chain for chain in chains.values()}
    core, secondary = _core_and_secondary("eeg")
    replaceable = {
        study
        for study, tasks in core.items()
        if all(secondary.get(task, set()) & (set(by_name) - {study}) for task in tasks)
    }
    # base's stimulus Cores stay in both sets (held out)
    assert not set(by_name) & replaceable
    base = launch.build_config(["eeg"], "base", "tiny")["data"]["study"]["steps"]
    # extended adds to base (its HBN movies: the whole of HBN)
    assert {k: chains[k] for k in base if k != "eeg_hbnvideo"} == {
        k: v for k, v in base.items() if k != "eeg_hbnvideo"
    }
    ghassemi = by_name["Ghassemi2018You"]["steps"]
    query = ghassemi["study"]["query"]
    assert query == "split == 'test'", f"Ghassemi2018You, unlabelled half only: {query}"
    marks = [key for key in ghassemi if key.startswith("mark_")]
    assert not marks, f"no NeuralBench task reads Ghassemi2018You's test half: {marks}"
    for study in set(by_name) & set(core) - {"Ghassemi2018You"}:
        assert _held_out_before_split(by_name[study]), study


def test_fnirs_preprocessing_matches_neuralbench_fnirs() -> None:
    import neuralbench

    path = Path(neuralbench.__file__).parent / "defaults" / "fnirs" / "config.yaml"
    neuro = yaml.safe_load(path.read_text("utf8"))["data"]["neuro"]
    tokenizers = launch.build_config(["fnirs"])["brain_model_config"]["tokenizers"]
    extractor = tokenizers["fnirs"]["extractor"]
    # pretraining keeps D1's FIR band-pass (fnirs.yaml reproduces its checkpoints)
    filtering = {"name", "filter_method", "iir_params", "on_filter_too_long"}
    expected = {k: v for k, v in neuro.items() if k not in filtering}
    assert {k: extractor.get(k) for k in expected} == expected
    assert extractor.get("filter_method", "fir") == "fir"
    # Universal Brain Model's cells take NeuralBench-fNIRS's preprocessing except the rate
    from neuralbench.registry import load_model_config

    yaml_neuro = load_model_config("universal_brain_fnirs")["data"]["neuro"]
    assert yaml_neuro == {"name": "PairedFnirsExtractor", "frequency": neuro["frequency"]}


def _dumped(extractor: dict[str, tp.Any] | None) -> dict[str, tp.Any]:
    """Every field of ``extractor``, defaults included."""
    if not extractor:
        return {}
    model = ns.extractors.BaseExtractor.model_validate(extractor)
    return model.model_dump(mode="json")


#: FnirsChannelFeatures fields placing a study's channels, fnirs.yaml's
PLACEMENT_KEYS = ("frames", "anchors", "channel_coordinates")


@pytest.fixture
def neuralbench_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A throwaway NeuralBench config: neuralbench reads one to load its model YAMLs."""
    config = dict.fromkeys(("USER", "ENTITY_NAME", "PROJECT_NAME"), "universal-brain")
    for name in ("DATA", "CACHE", "SAVE"):
        config[f"{name}_DIR"] = str(tmp_path / name.lower())
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf8")
    monkeypatch.setenv("NEURALBENCH_CONFIG", str(path))


@pytest.mark.usefixtures("neuralbench_config")
@pytest.mark.parametrize("device", launch.DEVICES)
def test_neuralbench_yamls_preprocess_as_the_pretraining(device: str) -> None:
    from neuralbench.registry import load_model_config

    config = load_model_config(f"universal_brain_{device}")
    tokenizer = launch.read_device(device, "extended")[0]["tokenizer"]
    extractor = _dumped(tokenizer["extractor"])
    if device == "fmri":
        assert extractor["projection"]["name"] == "CiftiProjector", "fslr32k only"
        assert config["compatible_spaces"] == [config["default_space"]] == ["fslr32k"]
    # fNIRS: the rate only, NeuralBench-fNIRS's band-pass as for every model
    neuro = {k: v for k, v in config["data"]["neuro"].items() if k != "infra"}
    assert neuro == {key: extractor[key] for key in neuro}
    # iEEG: the task's positions, with their regions and types
    positions = config["data"].get("channel_positions") or {}
    pretrained = _dumped(tokenizer["patchifiers"]["space"].get("position_extractor"))
    frame = {k: v for k, v in positions.items() if k not in PLACEMENT_KEYS}
    assert frame == {key: pretrained[key] for key in frame}
    if device == "fnirs":
        assert {key: positions.get(key, {}) for key in PLACEMENT_KEYS} == {
            key: pretrained.get(key) or {} for key in PLACEMENT_KEYS
        }
