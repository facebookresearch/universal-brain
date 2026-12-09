# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The universal_brain YAML tags, registered on :mod:`universal_brain.config_utils`'s loader:
study chains with the NeuralBench test data held out (:mod:`.neuralbench_holdout`)."""

import copy
import typing as tp

import yaml

from . import config_utils
from .config_utils import _mapping


def _study_chain(loader: yaml.Loader, node: yaml.Node) -> dict[str, tp.Any]:
    """``!study_chain {device, name, <kwargs>}``:
    :func:`~universal_brain.neuralbench_holdout.study_chain`."""

    from .neuralbench_holdout import study_chain

    kwargs = _mapping(loader, node)
    return study_chain(kwargs.pop("device"), kwargs.pop("name"), **kwargs)


def _neuralbench_holdout(loader: yaml.Loader, node: yaml.Node) -> dict[str, tp.Any]:
    """``!neuralbench_holdout {device, name, windows, offset, <MarkTestStimuli updates>}``."""

    from .neuralbench_holdout import MARKS, neuralbench_test_steps

    kwargs = _mapping(loader, node)
    device, name = kwargs.pop("device"), kwargs.pop("name")
    windows, offset = kwargs.pop("windows", False), kwargs.pop("offset", 0.0)
    steps = neuralbench_test_steps(device, name, windows=windows, offset=offset)
    for step in steps.values():
        if step["name"] in MARKS:
            step.update(kwargs)
    return steps


def _holdout_studies(loader: yaml.Loader, node: yaml.Node) -> dict[str, tp.Any]:
    """``!holdout_studies {names, study, holdout}``: ``<name>: !study`` of each of
    ``names``, updated with ``study``, chained to its NeuralBench holdout steps
    (``!neuralbench_holdout`` of ``holdout``) where it has some."""
    from .neuralbench_holdout import MARKS, neuralbench_test_steps

    kwargs = _mapping(loader, node)
    names = kwargs.pop("names")
    updates = dict(kwargs.pop("study", {}))
    holdout = dict(kwargs.pop("holdout", {}))
    if kwargs:
        raise ValueError(f"!holdout_studies: unknown keys {sorted(kwargs)}")
    device = holdout.pop("device")
    windows, offset = holdout.pop("windows", False), holdout.pop("offset", 0.0)
    studies: dict[str, tp.Any] = {}
    for name in names:
        study = config_utils.presets().study(name, **copy.deepcopy(updates))
        steps = neuralbench_test_steps(device, name, windows=windows, offset=offset)
        for step in steps.values():
            if step["name"] in MARKS:
                step.update(copy.deepcopy(holdout))
        studies[name] = (
            {"name": "Chain", "steps": {"study": study, **steps}} if steps else study
        )
    return studies


def _study_chains(loader: yaml.Loader, node: yaml.Node) -> dict[str, tp.Any]:
    """``!study_chains {device, names, timeline_mem_gb, <study_chain kwargs>}``: the
    :func:`~universal_brain.neuralbench_holdout.study_chain` of each of
    ``names``, keyed by its lowercase name, whose timelines take ``timeline_mem_gb``
    (``{default: GB, <name>: GB}``)."""
    from .neuralbench_holdout import study_chain

    kwargs = _mapping(loader, node)
    device, names = kwargs.pop("device"), kwargs.pop("names")
    mem_gb = kwargs.pop("timeline_mem_gb")
    chains: dict[str, tp.Any] = {}
    for name in names:
        chain = study_chain(device, name, **copy.deepcopy(kwargs))
        infra = chain["steps"]["study"]["timelines"]["infra"]
        infra["mem_gb"] = mem_gb.get(name, mem_gb["default"])
        chains[name.lower()] = chain
    return chains


def _openneuro_fmri_studies(loader: yaml.Loader, node: yaml.Node) -> dict[str, tp.Any]:
    """``!openneuro_fmri_studies {names, study, steps, fslr}``: ``<accession>: Chain`` of
    each of the OpenNeuro fMRI datasets ``names``, its ``!study`` updated with ``study``,
    then ``steps``; a dataset with test data of a NeuralBench-fMRI primary dataset cannot
    be listed. ``fslr: true`` reads each dataset's fs_LR twin (``<accession>Fslr``)
    instead."""

    from .neuralbench_holdout import neuralbench_test_steps

    kwargs = _mapping(loader, node)
    names = kwargs.pop("names")
    study, steps = kwargs.pop("study", {}), kwargs.pop("steps", {})
    fslr = bool(kwargs.pop("fslr", False))
    if kwargs:
        raise ValueError(f"!openneuro_fmri_studies: unknown keys {sorted(kwargs)}")
    if held := [n for n in names if neuralbench_test_steps("fmri", n)]:
        raise ValueError(
            f"!openneuro_fmri_studies: {', '.join(held)} have NeuralBench-fMRI test "
            "data, which their own subject IDs cannot hold out: remove them"
        )
    return {
        name.lower(): {
            "name": "Chain",
            "steps": {
                "study": config_utils.presets().study(
                    f"{name}Fslr" if fslr else name, **copy.deepcopy(study)
                ),
                **copy.deepcopy(steps),
            },
        }
        for name in names
    }


for _tag, _constructor in {
    "!study_chain": _study_chain,
    "!neuralbench_holdout": _neuralbench_holdout,
    "!holdout_studies": _holdout_studies,
    "!study_chains": _study_chains,
    "!openneuro_fmri_studies": _openneuro_fmri_studies,
}.items():
    config_utils._Loader.add_constructor(_tag, _constructor)  # type: ignore[arg-type]
