# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Folders, Slurm placement and YAML loader of the Universal Brain Model configs.

Every folder and Slurm setting below is read from the environment variable of the
same name (unset: the default shown, ``None`` leaving the choice to Slurm). Caches
and results go under :data:`UNIVERSAL_BRAIN_DIR` (exca cache entries are keyed by
config uid, so runs cannot collide); preset extractors and study timelines stay in
the shared preset cache of :data:`UNIVERSAL_BRAIN_PRESETS`. Configs are read by
:func:`read_yaml`, with the tags below, and merged by :func:`merge`.
"""

import copy
import importlib
import logging
import os
import re
import types
import typing as tp
from pathlib import Path

import yaml
from exca import ConfDict

LOGGER = logging.getLogger(__name__)

SLURM_PARTITION = os.getenv("SLURM_PARTITION") or None
SLURM_CONSTRAINT = os.getenv("SLURM_CONSTRAINT") or None
SLURM_QOS = os.getenv("SLURM_QOS") or None
SLURM_ACCOUNT = os.getenv("SLURM_ACCOUNT") or None
#: GPU feature extraction (text, audio and image embeddings of the stimuli)
EXTRACTOR_PARTITION = os.getenv("EXTRACTOR_PARTITION") or SLURM_PARTITION
EXTRACTOR_QOS = os.getenv("EXTRACTOR_QOS") or SLURM_QOS
#: CPU-only jobs (neuro extractors, study timelines, NeuralBench launchers)
CPU_PARTITION = os.getenv("CPU_PARTITION") or None
CPU_QOS = os.getenv("CPU_QOS") or None
WANDB_HOST = os.getenv("WANDB_HOST") or None
WANDB_ENTITY = os.getenv("WANDB_ENTITY") or None
#: One folder per study, named after its class (``neuralfetch`` downloads)
DATADIR = os.getenv("NEURALSET_STUDY_FOLDER") or str(Path.home() / "studies")
#: One fMRIPrep fsaverage tree per OpenNeuro fMRI dataset (``ds000003/...``)
OPENNEURO_FMRI_DIR = os.getenv("OPENNEURO_FMRI_PATH") or os.path.join(
    DATADIR, "openneuro_fmri"
)
#: One BIDS folder per OpenNeuro MEG dataset (``ds000117/`` ...)
OPENNEURO_MEG_DIR = os.getenv("OPENNEURO_MEG_PATH") or os.path.join(
    DATADIR, "openneuro_meg"
)
UNIVERSAL_BRAIN_DIR = os.getenv("UNIVERSAL_BRAIN_DIR") or str(
    Path.home() / "universal-brain"
)
CACHEDIR = os.getenv("CACHE_DIR") or os.path.join(UNIVERSAL_BRAIN_DIR, "cache")
RESULTS_DIR = os.getenv("SAVE_DIR") or os.path.join(UNIVERSAL_BRAIN_DIR, "results")
#: the pretraining runs, one folder per run
PRETRAINING_DIR = os.getenv("PRETRAINING_DIR") or os.path.join(RESULTS_DIR, "pretraining")
#: the packages each training job runs from a copy of (exca ``infra.workdir.copied``)
WORKDIR_PACKAGES = (os.getenv("WORKDIR_PACKAGES") or "universal_brain").split(",")
#: a module with :mod:`neuralset.presets`'s ``extractor`` and ``study``, e.g. one that
#: also places the preset jobs on your cluster's partitions
UNIVERSAL_BRAIN_PRESETS = os.getenv("UNIVERSAL_BRAIN_PRESETS") or "neuralset.presets"


def presets() -> types.ModuleType:
    """The :data:`UNIVERSAL_BRAIN_PRESETS` module."""
    return importlib.import_module(UNIVERSAL_BRAIN_PRESETS)


IMPORTS = "imports"


class _Loader(yaml.Loader):
    """Full YAML loader (``!!python/name:``) with the tags below."""


def _mapping(loader: yaml.Loader, node: yaml.Node) -> dict[str, tp.Any]:
    if not isinstance(node, yaml.MappingNode):
        raise yaml.constructor.ConstructorError(
            None, None, f"expected a mapping, got {node.id}", node.start_mark
        )
    return dict(loader.construct_mapping(node, deep=True))


def _cluster(loader: yaml.Loader, node: yaml.ScalarNode) -> tp.Any:
    """``!cluster NAME[/sub/path]``: a folder or Slurm constant of this module."""
    name, _, subpath = str(loader.construct_scalar(node)).partition("/")
    value = globals()[name]
    return os.path.join(value, subpath) if subpath else value


def _preset(loader: yaml.Loader, node: yaml.Node) -> dict[str, tp.Any]:
    """``!preset {id, <updates>}``: ``extractor`` of :func:`presets`."""
    updates = _mapping(loader, node)
    return presets().extractor(updates.pop("id"), **updates)


def _study(loader: yaml.Loader, node: yaml.Node) -> dict[str, tp.Any]:
    """``!study {name, <updates>}``: ``study`` of :func:`presets`."""
    updates = _mapping(loader, node)
    return presets().study(updates.pop("name"), **updates)


def _merge(loader: yaml.Loader, node: yaml.Node) -> dict[str, tp.Any]:
    """``!merge [<mapping>, ...]``: :func:`merge`."""

    if not isinstance(node, yaml.SequenceNode):
        raise yaml.constructor.ConstructorError(
            None, None, f"!merge expects a list, got {node.id}", node.start_mark
        )
    return merge(*loader.construct_sequence(node, deep=True))


for _tag, _constructor in {
    "!cluster": _cluster,
    "!preset": _preset,
    "!study": _study,
    "!merge": _merge,
}.items():
    _Loader.add_constructor(_tag, _constructor)  # type: ignore[arg-type]


def _import(module: str) -> None:
    """Import a module of a YAML's ``imports``, warning if it is not installed (e.g. the
    study classes of datasets without a public loader)."""
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as error:
        if not module.startswith(f"{error.name}.") and module != error.name:
            raise
        LOGGER.warning("%s is not installed: its studies are skipped", module)


def read_yaml(path: str | Path) -> dict[str, tp.Any]:
    """One YAML file, after importing its ``imports``, without them and its
    ``.``-prefixed anchor keys."""
    text = Path(path).read_text(encoding="utf8")
    # imports first: tags need the classes they register
    node = yaml.compose(text, Loader=_Loader)
    if isinstance(node, yaml.MappingNode):
        for key_node, value_node in node.value:
            if key_node.value == IMPORTS:
                for module in yaml.safe_load(yaml.serialize(value_node)):
                    _import(module)
    config = yaml.load(text, Loader=_Loader) or {}  # noqa: S506 (our own files)
    if not isinstance(config, dict):
        raise TypeError(f"{path} holds a {type(config).__name__}, not a mapping")
    return {
        key: value
        for key, value in config.items()
        if key != IMPORTS and not str(key).startswith(".")
    }


class _OverrideLoader(yaml.SafeLoader):
    """The safe loader, also reading ``1e-3`` as a float (YAML 1.1 needs ``1.0e-3``)."""


_OverrideLoader.add_implicit_resolver(  # copies the resolvers: SafeLoader is unchanged
    "tag:yaml.org,2002:float",
    # the YAML 1.2 core schema float, with an exponent (and no underscore)
    re.compile(r"^[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][-+]?[0-9]+$"),
    list("-+0123456789."),
)


def parse_overrides(items: tp.Iterable[str]) -> dict[str, tp.Any]:
    """Command-line ``KEY=VALUE`` items as ``{KEY: VALUE}``, each VALUE read as YAML
    (``1e-3`` as a float)."""
    overrides = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} is not KEY=VALUE")
        overrides[key] = yaml.load(value, Loader=_OverrideLoader)  # noqa: S506 (safe)
    return overrides


def _plain(value: tp.Any) -> tp.Any:
    """``value`` as plain dicts and lists (``ConfDict`` item assignment merges)."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def merge(*configs: tp.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    """``configs`` merged in order as an ``exca.ConfDict`` (dotted keys, ``=delete=``,
    ``=replace=``), as plain dicts."""
    merged = ConfDict()
    for config in configs:
        # copies: YAML aliases share their objects
        merged.update(copy.deepcopy(dict(config)))
    return _plain(merged)
