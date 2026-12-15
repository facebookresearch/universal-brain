# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Launch pretraining runs: one run (``--devices``) or every run of a grid
(``--grid NAME``: ``grids/NAME.yaml``)::

    python -m universal_brain.launch --devices eeg meg --size base
    python -m universal_brain.launch --devices fmri --stim fused --print
    python -m universal_brain.launch --grid scaling
    python -m universal_brain.launch --grid scaling --evaluate
    python -m universal_brain.launch --grid wsd \
        --cooldown <run folder>/epochs/epoch=119.ckpt --cooldown-epochs 12
"""

import argparse
import copy
import functools
import logging
import math
import pickle
import shlex
import shutil
import subprocess
import sys
import typing as tp
from pathlib import Path

import neuralset as ns
import torch
import yaml
from exca import ConfDict

from . import (
    config_utils,
    yaml_tags,  # noqa: F401  (registers the study-chain tags)
)

LOGGER = logging.getLogger(__name__)
FOLDER = Path(__file__).parent / "configs"
DEVICES = ("eeg", "meg", "ieeg", "fmri", "fnirs")  # run-name order
DATASETS = ("base", "extended")
STIM_LAYOUTS = ("fused", "separate")
STIM_DECODERS = ("separate", "shared")
FMRI_PATCHES = ("glasser+subcortex", "glasser", "fslr+subcortex", "fslr")
DEFAULT_FMRI_PATCHES = "glasser+subcortex"  # left out of run names
DEFAULT_STIM_FREQUENCY = 20.0
GPUS_PER_NODE = 8
MEM_GB_PER_GPU = 240  # jobs on part of a node


def model_sizes() -> dict[str, dict[str, tp.Any]]:
    """``size -> config overrides`` of ``model_sizes.yaml``."""
    return config_utils.read_yaml(FOLDER / "model_sizes.yaml")


@functools.cache  # slow: its tags derive every study's NeuralBench holdout
def read_device(
    device: str, dataset: str, exclusions: bool = False
) -> tuple[dict[str, tp.Any], dict[str, tp.Any]]:
    """``(device section, studies)`` of ``<device>.yaml`` for ``dataset``, with the
    recordings of ``exclusions/<device>.yaml`` left out (``exclusions``), shared
    between calls: deep-copy them before editing."""
    template = config_utils.read_yaml(FOLDER / "defaults.yaml")["device"]
    config = config_utils.read_yaml(FOLDER / f"{device}.yaml")
    section, datasets = config.pop("device"), config.pop("datasets")
    if config:
        raise ValueError(f"{device}.yaml: unknown keys {sorted(config)}")
    if datasets.get(dataset) is None:
        raise NotImplementedError(f"the {dataset} {device} set is not defined yet")
    section = config_utils.merge(template, section)
    layers = [datasets["base"]] + ([datasets[dataset]] if dataset != "base" else [])
    data = config_utils.merge(*layers)
    if "tokenizer" in data:
        section["tokenizer"] = config_utils.merge(section["tokenizer"], data["tokenizer"])
    studies = data["studies"]
    if exclusions:
        every = config_utils.merge(*(v for v in datasets.values() if v is not None))
        studies = excluded_studies(device, studies, _node_names(every["studies"]))
    return section, installed_studies(device, studies)


def _node_names(node: tp.Any) -> set[str]:
    """Every ``name`` in ``node``, at any depth."""
    names: set[str] = set()
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if isinstance(item.get("name"), str):
                names.add(item["name"])
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return names


def exclusion_query(entries: tp.Sequence[tp.Mapping[str, tp.Any]]) -> str | None:
    """Study query keeping what none of ``entries`` drops (each: a ``reason`` and a
    ``query`` on the study summary or exact ``timelines``); None if one drops all."""
    parts = []
    for entry in entries:
        keys = set(entry)
        drops = keys & {"query", "timelines", "all"}
        if "reason" not in keys or len(drops) != 1 or keys - {"reason", *drops}:
            raise ValueError(
                f"an exclusion needs a reason and one of query, timelines, all: {entry}"
            )
        if entry.get("all"):
            return None
        if "query" in entry:
            parts.append(entry["query"])
        else:
            parts.append(f"timeline in {sorted(entry['timelines'])!r}")
    return "not (" + " or ".join(f"({part})" for part in parts) + ")"


def _exclude(
    node: dict[str, tp.Any], queries: tp.Mapping[str, str | None], found: set[str]
) -> dict[str, tp.Any] | None:
    """``node`` (as :func:`_prune`'s) with each study of ``queries`` restricted to its
    query (None: the study left out)."""
    if node["name"] == "Chain":
        first = next(iter(node["steps"]))
        kept = _exclude(node["steps"][first], queries, found)
        return None if kept is None else {**node, "steps": {**node["steps"], first: kept}}
    if node["name"] in ("ConcatStudies", "ConcatSteps"):
        steps = {
            key: kept
            for key, step in node["steps"].items()
            if (kept := _exclude(step, queries, found)) is not None
        }
        return {**node, "steps": steps} if steps else None
    if node["name"] not in queries:
        return node
    found.add(node["name"])
    query = queries[node["name"]]
    if query is None:
        return None
    if node.get("query"):
        query = f"({node['query']}) and {query}"
    return {**node, "query": query}


def excluded_studies(
    device: str, studies: tp.Mapping[str, tp.Any], names: tp.Container[str] = ()
) -> dict[str, tp.Any]:
    """``studies`` without the recordings of ``exclusions/<device>.yaml`` (the
    per-dataset audit of the pretraining corpus), whose studies must be among ``names``
    (those of every dataset of ``<device>.yaml``)."""
    path = FOLDER / "exclusions" / f"{device}.yaml"
    if not path.exists():
        return dict(studies)
    queries = {
        name: exclusion_query(entries)
        for name, entries in (config_utils.read_yaml(path) or {}).items()
    }
    if names and (unknown := sorted(set(queries) - set(names))):
        raise ValueError(
            f"exclusions/{device}.yaml: not studies of {device}.yaml: {unknown}"
        )
    found: set[str] = set()
    kept_studies = {
        key: kept
        for key, chain in studies.items()
        if (kept := _exclude(chain, queries, found)) is not None
    }
    LOGGER.info("%s: exclusions applied to %d studies", device, len(found))
    return kept_studies


def _prune(
    node: dict[str, tp.Any], catalog: tp.Container[str], missing: set[str]
) -> dict[str, tp.Any] | None:
    """``node`` (a study, a Chain starting from one or a ConcatStudies of them) without
    the studies that are not in ``catalog``, which are added to ``missing``; None if
    none is left."""
    if node["name"] == "Chain":
        first = next(iter(node["steps"]))
        kept = _prune(node["steps"][first], catalog, missing)
        return None if kept is None else {**node, "steps": {**node["steps"], first: kept}}
    if node["name"] in ("ConcatStudies", "ConcatSteps"):
        steps = {
            key: kept
            for key, step in node["steps"].items()
            if (kept := _prune(step, catalog, missing)) is not None
        }
        return {**node, "steps": steps} if steps else None
    if node["name"] not in catalog:
        missing.add(node["name"])
        return None
    return node


def installed_studies(device: str, studies: tp.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    """``studies`` without the studies whose class is not installed (datasets without a
    public loader), with a warning."""
    catalog = set(ns.Study.catalog())
    missing: set[str] = set()
    kept = {
        key: pruned
        for key, chain in studies.items()
        if (pruned := _prune(chain, catalog, missing)) is not None
    }
    if missing:
        LOGGER.warning(
            "%s: %d studies are not installed, skipped: %s",
            device,
            len(missing),
            ", ".join(sorted(missing)),
        )
    return kept


def study_names(config: tp.Any) -> set[str]:
    """Names of the studies anywhere in ``config``."""
    catalog = ns.Study.catalog()
    names: set[str] = set()
    stack = [config]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("name") in catalog:
                names.add(node["name"])
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return names


def resources(gpus: int) -> dict[str, tp.Any]:
    """``gpus`` GPUs, on whole nodes beyond :data:`GPUS_PER_NODE`."""
    nodes = math.ceil(gpus / GPUS_PER_NODE)
    if gpus % nodes:
        raise ValueError(f"{gpus} GPUs do not split evenly over {nodes} nodes")
    per_node = gpus // nodes
    return {
        "nodes": nodes,
        "gpus_per_node": per_node,
        # 0: the whole node's memory
        "mem_gb": 0 if per_node == GPUS_PER_NODE else MEM_GB_PER_GPU * per_node,
    }


def run_name(
    devices: tp.Sequence[str],
    dataset: str,
    size: str,
    stim: str | None,
    stim_frequency: float | None = None,
    stim_decoder: str = "shared",
    decoder_depth: int | None = None,
    fmri_patches: str = DEFAULT_FMRI_PATCHES,
    highgamma: bool = False,
    exclusions: bool = False,
) -> str:
    """W&B name and results subfolder of a run, e.g. ``eeg+meg-base-small`` or
    ``meg-base-base-stim_fused_20hz_shared-dec1``."""
    stim_part = []
    if stim:
        frequency = DEFAULT_STIM_FREQUENCY if stim_frequency is None else stim_frequency
        shared = "_shared" if stim_decoder == "shared" else ""
        stim_part = [f"stim_{stim}_{frequency:g}hz{shared}"]
    depth = [f"dec{decoder_depth}"] if decoder_depth is not None else []
    patches = [fmri_patches] if fmri_patches != DEFAULT_FMRI_PATCHES else []
    extra = (["highgamma"] if highgamma else []) + (["excl"] if exclusions else [])
    return "-".join(
        ["+".join(devices), dataset, size, *stim_part, *depth, *patches, *extra]
    )


def share_positional_embeddings(
    tokenizer: dict[str, tp.Any], positional: tp.Mapping[str, tp.Any]
) -> None:
    """Give ``tokenizer`` the positional embeddings every tokenizer shares
    (``positional_embeddings`` of ``defaults.yaml``), so that tokens of every device
    (and the stimuli) at the same second, or the same place, read the same: its time
    patchifier's ``pos_embed`` is the shared clock, which no YAML sets; its space
    patchifier's is its own (e.g. MEG's sensor terms) over the shared embedding."""
    patchifiers = tokenizer.get("patchifiers") or {}
    if "time" in patchifiers:
        if "pos_embed" in patchifiers["time"]:
            raise ValueError(
                "the time pos_embed is the shared clock of defaults.yaml "
                f"(positional_embeddings.time), not {patchifiers['time']['pos_embed']}"
            )
        patchifiers["time"]["pos_embed"] = copy.deepcopy(dict(positional["time"]))
    if "space" in patchifiers:
        own = patchifiers["space"].get("pos_embed") or {}
        patchifiers["space"]["pos_embed"] = config_utils.merge(positional["space"], own)


def build_config(
    devices: tp.Sequence[str],
    dataset: str = "base",
    size: str = "base",
    stim: str | None = None,
    group: str = "default",
    overrides: tp.Mapping[str, tp.Any] | None = None,
    stim_frequency: float | None = None,
    stim_decoder: str = "shared",
    decoder_depth: int | None = None,
    balance_datasets: bool = True,
    fmri_patches: str = DEFAULT_FMRI_PATCHES,
    highgamma: bool = False,
    exclusions: bool = False,
) -> dict[str, tp.Any]:
    """Config of one run on ``devices`` (several: a joint run); ``stim_decoder``: the
    stimulus tokens' own decoders (``separate``) or the neuro decoder (``shared``);
    ``balance_datasets`` (beyond ``base``): equal shares of each device's draws for
    its base and extended studies; ``fmri_patches``: one of :data:`FMRI_PATCHES`;
    ``highgamma``: the high-gamma envelope of each device whose yaml has a ``highgamma``
    block (``ieeg.yaml``) too, in a tokenizer of its own (``<device>_highgamma``) tied
    to the device's (``PretrainedModel.tied_modalities``), each sampling half of the
    device's channels (the same number of tokens); ``exclusions``: without the
    recordings of ``exclusions/<device>.yaml`` (duplicates, broken or junk recordings);
    ``overrides`` set callbacks by name (``callbacks.EpochCheckpoint``)."""
    unknown = sorted(set(devices) - set(DEVICES))
    if not devices or unknown:
        raise ValueError(f"devices must be a non-empty subset of {DEVICES}")
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    if stim not in (None, *STIM_LAYOUTS):
        raise ValueError(f"stim must be None or one of {STIM_LAYOUTS}, got {stim!r}")
    if stim_decoder not in STIM_DECODERS:
        raise ValueError(
            f"stim_decoder must be one of {STIM_DECODERS}, got {stim_decoder!r}"
        )
    if fmri_patches not in FMRI_PATCHES:
        raise ValueError(
            f"fmri_patches must be one of {FMRI_PATCHES}, got {fmri_patches!r}"
        )
    if fmri_patches != DEFAULT_FMRI_PATCHES and "fmri" not in devices:
        raise ValueError(f"fmri_patches={fmri_patches!r} needs fmri among the devices")
    if not stim and stim_frequency is not None:
        raise ValueError("stim_frequency needs stim")
    sizes = model_sizes()
    if size not in sizes:
        raise ValueError(f"size must be one of {tuple(sizes)}, got {size!r}")
    for folder in (config_utils.CACHEDIR, config_utils.RESULTS_DIR):
        Path(folder).mkdir(parents=True, exist_ok=True)  # exca needs their parents
    names = [device for device in DEVICES if device in devices]
    defaults = config_utils.read_yaml(FOLDER / "defaults.yaml")
    del defaults["device"]  # the template of read_device
    positional = defaults.pop("positional_embeddings")
    sections: dict[str, dict[str, tp.Any]] = {}
    studies_by_device: dict[str, dict[str, tp.Any]] = {}
    extra_tokenizers: dict[str, dict[str, tp.Any]] = {}
    tied: dict[str, str] = {}  # extra tokenizer -> its device
    for device in names:
        section, studies_by_device[device] = copy.deepcopy(
            read_device(device, dataset, exclusions)
        )
        patches = section.pop("patches", {})
        if fmri_patches in patches:
            section["tokenizer"] = config_utils.merge(
                section["tokenizer"], patches[fmri_patches]
            )
        own_highgamma = section.pop("highgamma", None)
        if highgamma and own_highgamma is not None:
            section["tokenizer"]["patchifiers"]["space"]["num_sampled_patches"] //= 2
            extractor = own_highgamma.pop("extractor")  # not merged into the device's
            tokenizer = config_utils.merge(section["tokenizer"], own_highgamma)
            name = f"{device}_highgamma"
            extra_tokenizers[name] = {**tokenizer, "extractor": extractor}
            tied[name] = device
        sections[device] = section
    if highgamma and not tied:
        raise ValueError("highgamma needs a device with a highgamma block")
    # windows of a device's own duration (fNIRS: 30 s) and its own decoder depth (its
    # runs alone: a joint run's decoder, which every device shares, keeps the size's)
    segments = {
        name: section.pop("segment")
        for name, section in sections.items()
        if "segment" in section
    }
    depths = {
        name: section.pop("decoder_depth")
        for name, section in sections.items()
        if "decoder_depth" in section
    }
    dataset_weights = {
        name: section.pop("subset_weights")
        for name, section in sections.items()
        if "subset_weights" in section
    }
    n_devices = len(names)
    segmenter: dict[str, tp.Any] = {
        "trigger_query": " or ".join(
            dict.fromkeys(
                f"({section['trigger_query']})" for section in sections.values()
            )
        )
    }
    if segments and n_devices == 1:
        segmenter.update(next(iter(segments.values())))
    elif segments:
        common = defaults["data"]["segmenter"]
        segmenter["name"] = "DeviceSegmenter"
        segmenter["windows"] = {
            name: [segment["duration"], segment["stride"]]
            for name in names
            for segment in [segments.get(name, common)]
        }
        if tied:  # e.g. ieeg_highgamma: the windows of ieeg, not whole segments
            segmenter["tied"] = dict(tied)
    overlay = config_utils.read_yaml(FOLDER / "stim.yaml") if stim else {}
    # one copy each: the stimulus tokenizers share their patchifiers (a YAML alias)
    stim_tokenizers = {
        name: copy.deepcopy(tokenizer)
        for name, tokenizer in (overlay["tokenizers"][stim] if stim else {}).items()
    }
    device_tokenizers = [section["tokenizer"] for section in sections.values()]
    extra = [*extra_tokenizers.values(), *stim_tokenizers.values()]
    for tokenizer in [*device_tokenizers, *extra]:
        share_positional_embeddings(tokenizer, positional)
    if stim:
        stim_frequency = stim_frequency or DEFAULT_STIM_FREQUENCY
        for tokenizer in stim_tokenizers.values():
            extractor = tokenizer["extractor"]
            for item in extractor.get("extractors", [extractor]):
                item["frequency"] = stim_frequency
            if "windows" in segmenter:  # every window whole, padded per batch
                extractor["batch_transform"] = {"name": "Padding"}
                tokenizer["patchifiers"]["time"]["position_extractor"] = {
                    "name": "SampleTimes",
                    "frequency": stim_frequency,
                    "allow_missing": True,  # reads no event
                }

    masks = [{**section["mask"], "modality": name} for name, section in sections.items()]
    masks += [{**sections[device]["mask"], "modality": m} for m, device in tied.items()]
    masks += [{"name": "ModalityMask", "modality": m} for m in stim_tokenizers]
    mask = masks[0] if len(masks) == 1 else {"name": "CombinedMask", "masks": masks}
    callbacks: dict[str, dict[str, tp.Any]] = {}  # by name, a list once overridden
    reconstructed = [name for name in names if name != "fmri"]
    if reconstructed:
        callbacks["ReconstructionMonitor"] = {"modality": reconstructed[0]}
    for callback in overlay.get("callbacks", []):
        callbacks[callback["name"]] = {**callback, "modalities": list(stim_tokenizers)}
    # an equal share of the draws per device (and per base / extended studies of each)
    subsets: dict[str, list[str]] = {}
    balanced = balance_datasets and dataset != "base"
    if n_devices > 1 or balanced:
        for device, studies in studies_by_device.items():
            run_studies = study_names(studies)
            if balanced:
                base_config = read_device(device, "base")[1]
                base_studies = study_names(base_config)
                subsets[f"{device}/base"] = sorted(run_studies & base_studies)
                if extended := sorted(run_studies - base_studies):  # fNIRS: none
                    subsets[f"{device}/extended"] = extended
            else:
                subsets[device] = sorted(run_studies)
    subset_weights = {
        f"{device}/{key}": weight
        for device, weights in dataset_weights.items()
        for key, weight in weights.items()
        if balanced and len(subsets) > 1 and f"{device}/{key}" in subsets
    }
    sampling: dict[str, tp.Any] = {"subsets": subsets} if subsets else {}
    if subset_weights:
        sampling["subset_weights"] = subset_weights
    dataset_name = f"{dataset}_balanced" if balanced else dataset
    combined = {
        "wandb_config": {
            "group": group,
            "name": run_name(
                names,
                dataset_name,
                size,
                stim,
                stim_frequency,
                stim_decoder,
                decoder_depth,
                fmri_patches,
                highgamma,
                exclusions,
            ),
        },
        "data": {
            "study": {
                "steps": {
                    f"{name}_{key}": chain
                    for name, studies in studies_by_device.items()
                    for key, chain in studies.items()
                }
            },
            "segmenter": segmenter,
            "sampling": sampling,
        },
        "brain_model_config": {
            "tokenizers": {
                **{name: section["tokenizer"] for name, section in sections.items()},
                **extra_tokenizers,
                **stim_tokenizers,
            },
            "train_masking": mask,
            "validation_masking": {
                ("combined" if stim else "joint"): copy.deepcopy(mask)
            },
        },
        "callbacks": callbacks,
    }
    if tied:
        combined["brain_model_config"]["tied_modalities"] = [
            [device, name] for name, device in tied.items()
        ]
    model = sizes[size]
    placement = {"infra": resources(model["infra.gpus_per_node"])}
    config = config_utils.merge(defaults, combined, model, placement)
    if decoder_depth is None and depths and n_devices == 1:
        decoder_depth = next(iter(depths.values()))
    if decoder_depth is not None:
        config["brain_model_config"]["decoder"]["depth"] = decoder_depth
    if stim_tokenizers and stim_decoder == "separate":
        brain = config["brain_model_config"]
        decoder = config_utils.merge(brain["decoder"], overlay["decoder"])
        brain["decoders"] = {m: copy.deepcopy(decoder) for m in stim_tokenizers}
    config = config_utils.merge(config, overrides or {})
    config["callbacks"] = [
        {"name": name, **callback} for name, callback in config["callbacks"].items()
    ]
    return config


def summary(config: dict[str, tp.Any]) -> str:
    """The run's tokenizers, studies, model and resources, and its evaluation."""
    infra, data, wandb = config["infra"], config["data"], config["wandb_config"]
    brain = config["brain_model_config"]
    devices = [m for m in brain["tokenizers"] if m in DEVICES]
    gpus = infra["nodes"] * infra["gpus_per_node"]
    batch = data["batch_size"] * gpus
    folder = run_folder(config)
    evaluations = (
        "neuralbench " + shlex.join(neuralbench_args(device, folder))
        for device in devices
    )
    return "\n".join(
        [
            f"run: {wandb['name']} (W&B {wandb['project']} / {wandb['group']})",
            f"tokenizers: {', '.join(brain['tokenizers'])}",
            f"studies: {len(data['study']['steps'])} chains",
            f"model: encoder {brain['encoder_dim']} x {brain['encoder']['depth']}, "
            f"decoder {brain['decoder_dim']} x {brain['decoder']['depth']}, "
            f"lr {config['optim']['optimizer']['lr']:g}",
            f"resources: {infra['nodes']} node(s) x {infra['gpus_per_node']} GPUs, "
            f"{data['batch_size']} windows per GPU ({batch} per step), "
            f"{config['n_epochs']} epochs of {data['sampling']['train_samples'] // batch}"
            " steps",
            *(f"evaluate: {command}" for command in evaluations),
        ]
    )


def grids() -> dict[str, dict[str, tp.Any]]:
    """``name -> grid`` of the ``grids/<name>.yaml`` files."""
    return {
        path.stem: config_utils.read_yaml(path)
        for path in sorted((FOLDER / "grids").glob("*.yaml"))
    }


def grid_configs(name: str, overrides: tp.Mapping[str, tp.Any] | None = None) -> list:
    """Configs of every run of grid ``name``, with its, the run's and then
    ``overrides``."""
    grid = grids()[name]
    configs = []
    for run in grid["runs"]:
        run = dict(run)
        own = run.pop("overrides", {})
        merged = {**grid.get("overrides", {}), **own, **(overrides or {})}
        configs.append(build_config(**run, group=grid["group"], overrides=merged))
    return configs


NEURALBENCH_WRAPPERS = ("frozen_no-agg_attentive", "lpft_no-agg_attentive")


def neuralbench_args(device: str, run: Path) -> list[str]:
    """Arguments of the ``neuralbench`` command evaluating the run in folder ``run``
    (:func:`run_folder`) on ``device``'s Lite suite (every task without one)."""
    from neuralbench.registry import SUITES

    return [
        *(device, "lite" if "lite" in SUITES.get(device, {}) else "all"),
        *("-m", f"universal_brain_{device}", "-w", *NEURALBENCH_WRAPPERS),
        *("--checkpoint", str(run)),
    ]


def evaluations(configs: tp.Sequence[dict[str, tp.Any]]) -> list[list[str]]:
    """:func:`neuralbench_args` of each device of each of the ``configs``."""
    return [
        neuralbench_args(device, run_folder(config))
        for config in configs
        for device in DEVICES
        if device in config["brain_model_config"]["tokenizers"]
    ]


NEURALBENCH = (sys.executable, "-m", "neuralbench.cli")


def evaluate(configs: tp.Sequence[dict[str, tp.Any]]) -> None:
    """Submit the NeuralBench evaluations of the trained ``configs``."""
    for args in evaluations(configs):
        print("neuralbench", shlex.join(args), flush=True)
        subprocess.run([*NEURALBENCH, *args], check=True)


def queue_evaluations(
    configs: tp.Sequence[dict[str, tp.Any]], jobs: tp.Mapping[str, set[str]]
) -> None:
    """Queue :func:`evaluate`'s evaluations: one CPU job per run and device, after the
    run's ``jobs`` (run name -> its queued or running Slurm jobs)."""
    for config in configs:
        wandb = config["wandb_config"]
        for args in evaluations([config]):
            name = f"neuralbench_{wandb['group']}_{wandb['name']}_{args[0]}"
            schedule(jobs.get(wandb["name"], set()), [*NEURALBENCH, *args], name)


def schedule(after: set[str], command: list[str], name: str) -> None:
    """Run ``command`` on a CPU node once the ``after`` jobs have ended."""
    log = Path(config_utils.RESULTS_DIR) / "neuralbench" / "logs" / f"{name}-%j.out"
    log.parent.mkdir(parents=True, exist_ok=True)
    placement = {
        "--partition": config_utils.CPU_PARTITION,
        "--qos": config_utils.CPU_QOS,
        "--account": config_utils.SLURM_ACCOUNT,
    }
    sbatch = [
        *("sbatch", "--parsable", "--job-name", name, "--output", str(log)),
        *(item for flag, value in placement.items() if value for item in (flag, value)),
        *("--cpus-per-task", "8", "--mem", "64G", "--time", "240"),
        *([f"--dependency=afterany:{':'.join(sorted(after))}"] if after else []),
        *("--wrap", shlex.join(command)),
    ]
    job = subprocess.run(sbatch, check=True, capture_output=True, text=True)
    print(f"queued {name} as job {job.stdout.strip()} after {after}", flush=True)


def running_jobs(experiments: tp.Iterable) -> set[str]:
    """Slurm job (array) ids of the experiments still queued or running."""
    jobs = set()
    for experiment in experiments:
        if experiment.infra.status() == "running":
            with (experiment.infra.uid_folder() / "job.pkl").open("rb") as f:
                jobs.add(pickle.load(f).job_id.split("_")[0])
    return jobs


def cooldown(
    config: dict[str, tp.Any], checkpoint: Path, epochs: int
) -> dict[str, tp.Any]:
    """``config``'s run continued from ``checkpoint`` (one of its full epoch
    checkpoints) for ``epochs`` epochs, its lr decaying from the checkpoint's step to
    the end."""
    scheduler = config["optim"]["scheduler"]["name"]
    if scheduler != "WarmupStableDecay":
        raise ValueError(f"cooldowns decay a WarmupStableDecay lr, not {scheduler}")
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if "optimizer_states" not in state:
        raise ValueError(
            f"{checkpoint} holds the weights only: branch from full epoch checkpoints "
            "(callbacks.EpochCheckpoint.weights_only: false)"
        )
    done = state["epoch"] + 1
    name = config["wandb_config"]["name"]
    return config_utils.merge(
        config,
        {
            "n_epochs": done + epochs,
            "optim.scheduler.decay_start": state["global_step"],
            "wandb_config.name": f"{name}-cooldown{done}+{epochs}",
        },
    )


def _grid(config: dict[str, tp.Any]) -> tp.Callable[..., list[dict[str, tp.Any]]]:
    """``neuraltrain.utils.run_grid`` of the run of ``config``, on its seed."""
    from neuraltrain.pretrain.main import PretrainingExperiment
    from neuraltrain.utils import run_grid

    wandb = config["wandb_config"]
    return functools.partial(
        run_grid,
        PretrainingExperiment,
        f"{wandb['group']}_{wandb['name']}",
        ConfDict(config),
        {"seed": [config["seed"]]},
        job_name_keys=["infra.job_name"],
        combinatorial=True,
        overwrite=False,
        infra_mode="retry",
    )


def run_folder(config: dict[str, tp.Any]) -> Path:
    """The folder of the run of ``config``: its ``config.yaml`` and checkpoints."""
    (run,) = _grid(config)(dry_run=True)
    return Path(run["infra"]["folder"])


def launch(
    config: dict[str, tp.Any], dry_run: bool = False, resume_from: Path | None = None
) -> set[str]:
    """Submit the run unless running or done, resuming from ``resume_from`` (copied as
    its ``last.ckpt``, which must not exist yet); returns its queued or running jobs."""
    from neuraltrain.pretrain.main import PretrainingExperiment

    grid = _grid(config)
    if resume_from is not None:
        last = run_folder(config) / "last.ckpt"
        if last.exists():
            raise FileExistsError(f"{last} exists: the run already started")
        print(f"resuming from {resume_from} ({last})", flush=True)
        if not dry_run:
            last.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(resume_from, last)
    configs = grid(dry_run=dry_run)
    if dry_run:
        return set()
    return running_jobs(PretrainingExperiment(**c) for c in configs)


def main(argv: tp.Sequence[str] | None = None) -> list[dict[str, tp.Any]]:
    parser = argparse.ArgumentParser(
        prog="python -m universal_brain.launch",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--grid", choices=tuple(grids()), help="every run of a grid")
    parser.add_argument("--devices", nargs="+", choices=DEVICES)
    parser.add_argument("--dataset", choices=DATASETS, default="base")
    parser.add_argument("--size", choices=tuple(model_sizes()), default="base")
    parser.add_argument(
        "--stim", choices=STIM_LAYOUTS, help="stimulus targets (default: none)"
    )
    parser.add_argument(
        "--stim-frequency",
        type=float,
        help=f"rate of the stimulus tokens (default: {DEFAULT_STIM_FREQUENCY:g} Hz)",
    )
    parser.add_argument(
        "--stim-decoder",
        choices=STIM_DECODERS,
        default="shared",
        help="the neuro decoder (default), or the stimulus tokens' own decoders",
    )
    parser.add_argument(
        "--decoder-depth",
        type=int,
        help="depth of the neuro decoder (default: the size's)",
    )
    parser.add_argument(
        "--balance-datasets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="beyond base: equal shares of each device's draws for its base and "
        "extended studies (default: on)",
    )
    parser.add_argument(
        "--fmri-patches",
        choices=FMRI_PATCHES,
        default=DEFAULT_FMRI_PATCHES,
        help="fMRI patches: Glasser areas or fs_LR 32k triangles, +subcortex: with the "
        "subcortical voxels too (default: %(default)s)",
    )
    parser.add_argument(
        "--highgamma",
        action="store_true",
        help="the high-gamma envelope too (ieeg: ieeg_highgamma), with the channels and "
        "masked patches of its device's tokens, each on half of the device's channels",
    )
    parser.add_argument(
        "--exclusions",
        action="store_true",
        help="without the recordings of configs/exclusions/<device>.yaml: duplicates, "
        "broken or junk recordings found by the per-dataset audit of the corpus",
    )
    parser.add_argument("--group", default="default", help="W&B group")
    parser.add_argument(
        "--cooldown",
        type=Path,
        metavar="CKPT",
        help="a new run continuing the run from CKPT, one of its full epoch "
        "checkpoints, over which its WarmupStableDecay lr decays",
    )
    parser.add_argument(
        "--cooldown-epochs", type=int, metavar="K", help="epochs of the --cooldown run"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--print", action="store_true", help="print the config")
    action.add_argument("--dry-run", action="store_true", help="do not submit")
    action.add_argument(
        "--prepare", action="store_true", help="build the data caches in this process"
    )
    action.add_argument(
        "--evaluate",
        action="store_true",
        help="submit the NeuralBench Lite evaluations of the trained runs now",
    )
    parser.add_argument(
        "--no-neuralbench",
        action="store_true",
        help="do not queue the NeuralBench evaluations after the trainings",
    )
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_intermixed_args(argv)
    try:
        overrides = config_utils.parse_overrides(args.overrides)
    except ValueError as error:
        parser.error(str(error))
    if args.grid is not None:
        configs = grid_configs(args.grid, overrides)
    elif args.devices:
        configs = [
            build_config(
                args.devices,
                args.dataset,
                args.size,
                args.stim,
                args.group,
                overrides,
                args.stim_frequency,
                args.stim_decoder,
                args.decoder_depth,
                args.balance_datasets,
                args.fmri_patches,
                args.highgamma,
                args.exclusions,
            )
        ]
    else:
        parser.error("give --devices or --grid")
    if (args.cooldown is None) != (args.cooldown_epochs is None):
        parser.error("--cooldown and --cooldown-epochs go together")
    if args.cooldown is not None:
        if len(configs) != 1:
            parser.error(f"--cooldown continues one run, not {len(configs)}")
        configs = [cooldown(configs[0], args.cooldown, args.cooldown_epochs)]
    if args.evaluate:
        evaluate(configs)
        return configs
    jobs: dict[str, set[str]] = {}
    for config in configs:
        if args.print:
            yaml.safe_dump(config, sys.stdout, sort_keys=False, width=100)
            continue
        print(summary(config), flush=True)
        if args.prepare:
            from neuraltrain.pretrain.main import PretrainingExperiment

            PretrainingExperiment(**config).data.prepare()
        else:
            jobs[config["wandb_config"]["name"]] = launch(
                config, dry_run=args.dry_run, resume_from=args.cooldown
            )
    if not (args.print or args.prepare or args.dry_run or args.no_neuralbench):
        queue_evaluations(configs, jobs)
    return configs


if __name__ == "__main__":
    main()
