# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Steps removing the NeuralBench test data from the pretraining studies.

For a pretraining study, :func:`neuralbench_test_steps` reads the NeuralBench
primary datasets of one device (``meg``, ``eeg``) on that study from their task
configs, and adds one ``MarkTestStimuli`` per dataset: it runs the task's own
steps up to its ``split`` step on a copy of the events, and marks what the test
split holds out (the test stimuli, or the recordings of the test subjects). The
studies of :data:`SIBLINGS` also get one ``MarkSiblingTest`` per dataset of their
siblings: NeuralBench datasets of the same participants on another device (or in
another study class), whose split runs on the sibling's own events. One
``QueryEvents`` then removes them.
"""

import copy
import functools
import logging
import typing as tp

import neuralset as ns
from exca import ConfDict
from neuralbench import registry
from neuralbench.data import Data

from . import (
    config_utils,
    transforms,  # noqa: F401  (registers MarkTestStimuli)
)

LOGGER = logging.getLogger(__name__)

#: Studies without a NeuralBench task that share participants with a study that
#: has one: they hold out its test participants. Its split must assign
#: participants whatever the study's other subjects: a ``DeterministicSplit`` by
#: participant ID (study prefix removed), or a ``PredefinedSplit`` query on a
#: participant attribute (e.g. HBN's release).
SHARED_PARTICIPANTS: dict[str, str] = {
    # meg
    "LarsonPrior2013AddingRest": "LarsonPrior2013AddingMotor",
    "Nugent2022NimhRest": "Nugent2022NimhOddball",
    "Nugent2022NimhAirpuff": "Nugent2022NimhOddball",
    # MOUS reading / listening: the participants of meg/sex (resting state)
    "Schoffelen2019TwoRead": "Schoffelen2019TwoRest",
    "Schoffelen2019TwoListen": "Schoffelen2019TwoRest",
    # eeg: the movie-watching recordings of the HBN participants
    "Shirazi2024HbnVideo": "Shirazi2024Hbn",
    # fmri: the 7T movie runs of the HCP-YA participants
    "VanEssen2012HumanMovie": "VanEssen2012HumanRest",
}


#: The HCP Young Adult studies: one participant ID space on both devices
_HCP_MEG = (
    "LarsonPrior2013AddingRest",
    "LarsonPrior2013AddingMotor",
    "LarsonPrior2013AddingWorkingMemory",
    "LarsonPrior2013AddingStoryMath",
)
_HCP_FMRI = ("VanEssen2012HumanMovie", "VanEssen2012HumanRest", "VanEssen2012HumanTask")
#: Levy2026Noninvasive: the 5 persons recorded with both devices, by the BCBL code in
#: their file names (EEG ``<id>_DECOMEG_S<n>_<code>_*``, MEG ``<n>_<code>/``)
_LEVY_MEG_TO_EEG = {"S19": "002", "S15": "003", "S22": "006", "S20": "020", "S23": "022"}
#: NOD ID (MEG and fMRI) -> HAD-MEEG ID of the same person (identical T1w scans)
_NOD_TO_HAD = {
    "sub-05": "13", "sub-07": "20", "sub-08": "06", "sub-10": "15", "sub-12": "01",
    "sub-13": "09", "sub-14": "03", "sub-15": "07", "sub-16": "08", "sub-17": "05",
    "sub-20": "02", "sub-21": "10", "sub-22": "12", "sub-25": "04", "sub-28": "19",
}  # fmt: skip
#: Their siblings: NOD's image (primary dataset on MEG and fMRI, split by participant)
_NOD_IN_HAD = tuple(
    {"device": device, "study": study, "subjects": _NOD_TO_HAD}
    for device, study in (("meg", "Zhang2025LargeMeg"), ("fmri", "Gong2023Large"))
)
#: Motol (Prague) SEEG: the Kalinova2026Temporal IDs of Hammer2024Antagonistic's
#: participants, by their shared contacts (same bipolar names, coordinates within 1 mm)
_HAMMER_TO_KALINOVA = {
    "P18": "P1",
    "P19": "P2",
    "P20": "P3",
    "P22": "P4",
    "P23": "P6",
    "P24": "P7",
    "P25": "P8",
}
#: Duan2026OmniIeeg (Omni-iEEG) patients that other iEEG pretraining studies hold under
#: other IDs (Omni ID -> ID here): copies of their recordings, or other recordings of
#: the same persons (Universal Brain Model leakage audit, 28 Nov 2026). Omni is a primary
#: dataset whose tasks all hold out whole patients (its release's test patients), so its
#: siblings hold these persons out whole when they have test or validation data there.
_IN_OMNI: dict[str, dict[str, str]] = {
    # copies: the continuous recordings Omni's hup clips are cut from (on the signal);
    # PennEPI IDs by the HUP patients' same-named contacts (~5 mm apart)
    "Sinha2026Pennepi": {
        "hupHUP097": "PennEPI00006", "hupHUP105": "PennEPI00008",
        "hupHUP107": "PennEPI00010", "hupHUP114": "PennEPI00013",
        "hupHUP130": "PennEPI00019", "hupHUP133": "PennEPI00021",
        "hupHUP135": "PennEPI00023", "hupHUP138": "PennEPI00024",
        "hupHUP141": "PennEPI00026", "hupHUP142": "PennEPI00027",
        "hupHUP146": "PennEPI00031", "hupHUP150": "PennEPI00032",
        "hupHUP151": "PennEPI00033", "hupHUP157": "PennEPI00036",
        "hupHUP158": "PennEPI00037", "hupHUP160": "PennEPI00038",
        "hupHUP162": "PennEPI00040", "hupHUP163": "PennEPI00041",
        "hupHUP164": "PennEPI00042", "hupHUP165": "PennEPI00043",
        "hupHUP166": "PennEPI00044", "hupHUP171": "PennEPI00047",
        "hupHUP172": "PennEPI00048", "hupHUP173": "PennEPI00049",
        "hupHUP177": "PennEPI00053", "hupHUP180": "PennEPI00214",
        "hupHUP185": "PennEPI00058", "hupHUP187": "PennEPI00060",
        "hupHUP188": "PennEPI00061", "hupHUP190": "PennEPI00063",
    },
    # copies: the same recordings, by HUP number
    "Wagenaar2015CollaboratingPenn": {f"hupHUP{n}": f"HUP{n}" for n in (
        "060", "064", "065", "070", "074", "075", "080", "082", "086", "087", "088",
        "089", "094", "106", "111", "116", "117", "123", "126", "132", "133", "134",
        "139", "140", "148", "179", "181",
    )},
    # copies: ictal clips inside Omni's hup clips (on the signal), in both releases
    **dict.fromkeys(("Pattnaik2023Seizure", "Pattnaik2023SeizureProcessed"), {
        f"hupHUP{n}": f"HUP{n}" for n in (
        "064", "065", "070", "074", "075", "080", "086", "087", "088", "089", "094",
        "105", "106", "107", "111", "114", "116", "123", "126", "130", "132", "133",
        "134", "135", "138", "139", "140", "142", "144", "146", "148", "150", "151",
        "157", "158", "162", "163", "164", "166", "171", "172", "177", "181", "185",
        "187", "188", "190",
    )}),
    # copies: an Omni hup clip inside one of its sessions (on the signal)
    "Ramayya2025Human": {f"hupHUP{n}": f"HUP{n}" for n in (
        "133", "139", "140", "142", "146", "150", "157", "160", "165", "171", "179",
        "181", "187",
    )},
    # same persons: Omni's openieegDetroit patients (Zhang2025Self's EDFs, md5) at
    # identical fsaverage coordinates of their contacts
    "Hatano2026InternalPart1": {f"openieegDetroit{k}": v for k, v in {
        "001": "001", "002": "002", "003": "003", "004": "004", "005": "005",
        "007": "006", "008": "007", "009": "008", "010": "009", "011": "010",
        "012": "011", "013": "012", "014": "013", "016": "014", "017": "015",
        "018": "016", "019": "017", "020": "018", "021": "019", "023": "020",
        "024": "021", "025": "022", "026": "023", "027": "024", "028": "025",
        "029": "026", "030": "027", "031": "028", "033": "029", "034": "030",
        "035": "031", "036": "032", "037": "033", "038": "034", "039": "035",
        "040": "036", "042": "037", "043": "038", "044": "039", "045": "040",
        "046": "041", "047": "042", "049": "043", "050": "044", "051": "045",
        "052": "046", "053": "047", "054": "048", "055": "049", "056": "050",
        "057": "051", "058": "052", "059": "053", "060": "054", "061": "055",
        "062": "056", "063": "057", "064": "058", "066": "059", "067": "060",
        "068": "061", "070": "062", "071": "063", "072": "064", "074": "065",
    }.items()},
    "Hatano2026InternalPart2": {f"openieegDetroit{k}": v for k, v in {
        "075": "066", "076": "067", "078": "068", "079": "069", "080": "070",
        "081": "071", "082": "072", "083": "073", "084": "074", "085": "075",
        "086": "076", "087": "077", "088": "078", "089": "079", "090": "080",
        "091": "081", "092": "082", "093": "083", "094": "084", "095": "085",
        "096": "086", "097": "087", "098": "088", "099": "089", "100": "090",
        "101": "091", "102": "092", "103": "093", "104": "094", "105": "095",
        "106": "096", "107": "097", "108": "098", "109": "099", "110": "100",
        "111": "101", "112": "102", "113": "103", "114": "104", "115": "105",
        "116": "106", "117": "107", "118": "108", "119": "109", "120": "110",
        "122": "111", "123": "112", "124": "113", "125": "114", "126": "115",
        "127": "116", "128": "117", "129": "118", "130": "119", "131": "120",
        "132": "121", "133": "122", "134": "123", "135": "124",
    }.items()},
    "Sakakura2023Developmental": {f"openieegDetroit{k}": v for k, v in {
        "001": "041", "002": "063", "004": "008", "005": "036", "007": "064",
        "011": "023", "013": "075", "014": "066", "016": "009", "017": "074",
        "018": "032", "020": "046", "021": "068", "022": "030", "025": "053",
        "027": "086", "028": "018", "029": "031", "030": "024", "033": "062",
        "035": "056", "036": "089", "038": "054", "039": "037", "040": "058",
        "042": "070", "043": "014", "044": "001", "045": "049", "047": "076",
        "049": "003", "051": "002", "054": "092", "055": "005", "057": "026",
        "058": "050", "059": "067", "062": "095", "065": "047", "066": "012",
        "067": "045", "068": "079", "070": "042", "071": "051", "077": "025",
        "078": "038", "080": "084", "083": "019", "084": "006", "085": "081",
        "088": "057", "093": "040", "095": "091", "096": "033", "098": "039",
        "100": "007", "101": "052", "102": "087", "103": "034", "104": "048",
        "106": "094", "107": "004", "110": "017", "114": "015", "115": "022",
        "116": "013", "118": "083", "120": "069", "125": "097", "127": "098",
        "131": "099", "132": "100", "134": "102", "135": "104",
    }.items()},
    "Kanno2025Dynamic": {f"openieegDetroit{k}": v for k, v in {
        "001": "047", "006": "042", "011": "017", "016": "004", "018": "029",
        "022": "016", "023": "065", "026": "085", "027": "088", "030": "018",
        "032": "043", "038": "060", "039": "036", "042": "074", "044": "001",
        "045": "057", "047": "078", "052": "019", "053": "058", "054": "093",
        "056": "024", "060": "076", "061": "040", "069": "054", "072": "067",
        "073": "032", "075": "006", "077": "021", "078": "038", "079": "034",
        "080": "086", "085": "081", "090": "070", "091": "015", "092": "052",
        "093": "046", "094": "097", "096": "030", "101": "059", "113": "041",
        "116": "008", "119": "072", "121": "027", "125": "098", "135": "107",
    }.items()},
    "Kochi2025Whole": {f"openieegDetroit{k}": v for k, v in {
        "001": "047", "006": "042", "007": "068", "008": "087", "011": "017",
        "018": "029", "023": "065", "026": "085", "027": "088", "030": "018",
        "032": "043", "038": "060", "039": "036", "040": "064", "042": "074",
        "045": "057", "047": "078", "052": "019", "053": "058", "054": "093",
        "056": "024", "060": "076", "061": "040", "069": "054", "072": "067",
        "073": "032", "078": "038", "079": "034", "080": "086", "085": "081",
        "090": "070", "091": "015", "092": "052", "093": "046", "096": "030",
        "101": "059", "113": "041", "116": "008", "119": "072", "121": "027",
        "125": "098", "127": "100", "135": "107",
    }.items()},
    # same persons: RIDs by the HUP patients' same-named contacts (~5 mm apart)
    "Pattnaik2025Normative": {
        "hupHUP064": "RID0054", "hupHUP065": "RID0055", "hupHUP070": "RID0060",
        "hupHUP082": "RID0013", "hupHUP086": "RID0018", "hupHUP087": "RID0020",
        "hupHUP094": "RID0051", "hupHUP097": "RID0033", "hupHUP105": "RID0101",
        "hupHUP106": "RID0143", "hupHUP107": "RID0117", "hupHUP116": "RID0175",
        "hupHUP117": "RID0648", "hupHUP123": "RID0193", "hupHUP126": "RID0089",
        "hupHUP134": "RID0194", "hupHUP135": "RID0274", "hupHUP138": "RID0278",
        "hupHUP140": "RID0320", "hupHUP141": "RID0294", "hupHUP146": "RID0301",
        "hupHUP148": "RID0267", "hupHUP150": "RID0322", "hupHUP151": "RID0309",
        "hupHUP157": "RID0365", "hupHUP158": "RID0382", "hupHUP160": "RID0381",
        "hupHUP171": "RID0371", "hupHUP172": "RID0440", "hupHUP173": "RID0031",
        "hupHUP177": "RID0424", "hupHUP179": "RID0139", "hupHUP180": "RID0476",
        "hupHUP181": "RID0490", "hupHUP185": "RID0332", "hupHUP188": "RID0472",
        "hupHUP190": "RID0405",
    },
    # same persons, RAM IDs: HUP patients by same-named contacts (~4 mm apart);
    # sourcesink / Multicenter pt1, pt2 = R1162N, R1149N (contact names, age, sex)
    **dict.fromkeys(("Herrema2024Fr1", "Herrema2024Pal1", "Herrema2024Pal2"), {
        "Multicenterpt01": "R1162N", "Multicenterpt2": "R1149N", "hupHUP094": "R1001P",
        "hupHUP097": "R1003P", "hupHUP105": "R1066P", "hupHUP107": "R1089P",
        "hupHUP114": "R1159P", "hupHUP116": "R1148P", "hupHUP133": "R1264P",
        "hupHUP138": "R1293P", "sourcesinkpt1": "R1162N", "sourcesinkpt2": "R1149N",
    }),
}  # fmt: skip

#: Pretraining studies sharing participants with NeuralBench datasets whose split the
#: study's own events cannot reproduce: datasets of another device, or splits not by
#: participant ID. ``(device, study) -> siblings``, each ``{"device", "study"}`` (every
#: NeuralBench primary dataset of ``study`` on ``device``) with an optional ``label``
#: (suffix of its step names: a second entry of the same sibling) and the
#: ``MarkSiblingTest`` options ``subjects`` (sibling ID -> ID here), ``prefixes``,
#: ``numeric_ids``, ``key``, ``participants``, ``match`` and ``stems``.
SIBLINGS: dict[tuple[str, str], tuple[dict[str, tp.Any], ...]] = {
    # HCP-YA: MEG and fMRI of the same participants (fMRI split by family)
    **{
        ("meg", name): tuple({"device": "fmri", "study": s} for s in _HCP_FMRI)
        for name in _HCP_MEG
    },
    **{
        ("fmri", name): tuple({"device": "meg", "study": s} for s in _HCP_MEG)
        for name in _HCP_FMRI
    },
    # NOD: the EEG, MEG and fMRI sessions of the same participants
    ("eeg", "Zhang2025LargeEeg"): (
        {"device": "meg", "study": "Zhang2025LargeMeg"},
        {"device": "fmri", "study": "Gong2023Large"},
    ),
    # Shen2019Deep shows other persons 5 of NOD's test images (the same ImageNet files)
    ("fmri", "Shen2019Deep"): (
        {
            "device": "fmri",
            "study": "Gong2023Large",
            "participants": False,
            "key": "filepath",
            "stems": True,
        },
    ),
    # BOLD5000 shows other persons 30 of NOD's test images (the same ImageNet files)
    ("fmri", "Chang2019Bold5000"): (
        {
            "device": "fmri",
            "study": "Gong2023Large",
            "participants": False,
            "key": "filepath",
            "stems": True,
        },
    ),
    # HAD-MEEG: same persons and clips (MEG video splits by class); everyone's test clips
    ("eeg", "Zhang2026LargeEeg"): (
        {"device": "meg", "study": "Zhang2026LargeMeg"},
        {
            "device": "meg",
            "study": "Zhang2026LargeMeg",
            "participants": False,
            "key": "class_name",
            "match": ("class_name",),
            "label": "stimuli",
        },
        *_NOD_IN_HAD,
    ),
    ("meg", "Zhang2026LargeMeg"): _NOD_IN_HAD,
    # Rest-Hold-Move PD: its MEG is the target of iEEG meg_sensors (split by recording)
    ("meg", "Rassoulou2024Exploring"): (
        {"device": "ieeg", "study": "Rassoulou2024Exploring"},
    ),
    # Levy2026Noninvasive: the both-device persons' sentences; everyone's test sentences
    ("eeg", "Levy2026NoninvasiveEeg"): (
        {
            "device": "meg",
            "study": "Levy2026NoninvasiveMeg",
            "subjects": _LEVY_MEG_TO_EEG,
            "key": "sentence",
        },
        {
            "device": "meg",
            "study": "Levy2026NoninvasiveMeg",
            "participants": False,
            "key": "sentence",
            "match": ("sentence",),
            "label": "stimuli",
        },
    ),
    ("meg", "Levy2026NoninvasiveMeg"): (
        {
            "device": "eeg",
            "study": "Levy2026NoninvasiveEeg",
            "subjects": {eeg: meg for meg, eeg in _LEVY_MEG_TO_EEG.items()},
            "key": "sentence",
        },
        {
            "device": "eeg",
            "study": "Levy2026NoninvasiveEeg",
            "participants": False,
            "key": "sentence",
            "match": ("sentence",),
            "label": "stimuli",
        },
    ),
    # Hinss2021Open: the Neuroergonomics 2021 competition's preprocessed copy of
    # Hinss2023Open's (COG-BCI, mental_workload's primary dataset) MATB sessions,
    # P<k>/S<j> being sub-<k>/ses-S<j>: its test and validation participants
    ("eeg", "Hinss2021Open"): (
        {
            "device": "eeg",
            "study": "Hinss2023Open",
            "subjects": {f"sub-{k:02d}": str(k) for k in range(1, 16)},
        },
    ),
    # Shin2017 hBCI: simultaneous EEG and fNIRS (fNIRS IDs zero-padded)
    **{
        ("eeg", name): (
            {"device": "fnirs", "study": "Shin2017OpenFnirs", "numeric_ids": True},
        )
        for name in ("Shin2017OpenA", "Shin2017OpenB")
    },
    # Motol SEEG: Kalinova's persons of attention_direction
    ("ieeg", "Kalinova2026Temporal"): (
        {
            "device": "ieeg",
            "study": "Hammer2024Antagonistic",
            "subjects": _HAMMER_TO_KALINOVA,
        },
    ),
    # Omni-iEEG's sources (Duan2026OmniIeeg and its HFO set, NeuralBench primary datasets,
    # every task split by patient): their test and validation patients; the Omni ID is the
    # cohort's name and the study's ID (Kuroda2025Localization: Detroit001-135 as 01-135)
    **{
        ("ieeg", study): tuple(
            {"device": "ieeg", "study": omni, "prefixes": prefixes, **options}
            for omni in ("Duan2026OmniIeeg", "Duan2026OmniIeegHfo")
        )
        for study, prefixes, options in (
            ("Zhang2025Self", ("openieeg",), {}),
            ("Kuroda2025Localization", ("openieegDetroit",), {"numeric_ids": True}),
            ("Bernabei2023Quantitative", ("hup",), {}),
            ("Fedele2017Resection", ("zurich",), {}),
            ("Gunnarsdottir2022Source", ("sourcesink", "Multicenter"), {}),
            ("Li2021Neural", ("Multicenter", "sourcesink"), {}),
        )
    },
    # Omni-iEEG's patients under other IDs, and Duan2026OmniIeegHfo's (49 of them, same
    # IDs) where the study holds some
    **{
        ("ieeg", study): tuple(
            {"device": "ieeg", "study": omni, "subjects": subjects}
            for omni in ("Duan2026OmniIeeg", "Duan2026OmniIeegHfo")
            if omni == "Duan2026OmniIeeg" or study != "Hatano2026InternalPart2"
        )
        for study, subjects in _IN_OMNI.items()
    },
}


#: Columns identifying the stimuli of a study where NeuralBench rewrites the split
#: key (``MarkTestStimuli.match``): Nieuwland's word split groups the two versions
#: of each sentence into a new ``sequence_id``, on the sites it keeps; the test
#: sentences are held out at every site.
MATCH: dict[str, tuple[str, ...]] = {"Nieuwland2018Large": ("sentence",)}

#: NOD's (fmri/image) test images that are THINGS pictures (THINGS reuses ImageNet
#: images), by their THINGS names
_NOD_IN_THINGS = (
    "blimp_03n", "bottle_02n", "candle_06n", "cooker_11s", "fig_06n", "forklift_08n",
    "heater_06s", "stethoscope_11s", "weasel_05n",
)  # fmt: skip

#: NeuralBench test stimuli that a pretraining study shows under its own file names,
#: matched by content: ``(device, study) -> (trigger, file stems)``. Their events are held
#: out, without ``window``: the study's recordings are not NeuralBench's test data (other
#: persons, or another device).
SHARED_TEST_STIMULI: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {
    # fmri/visual_category (NSD): 25 test images are BOLD5000 COCO pictures
    ("fmri", "Chang2019Bold5000"): (
        "Image",
        tuple(
            f"COCO_train2014_{n:012d}"
            for n in (
                1496, 14546, 30565, 45840, 88449, 105881, 106154, 116526, 128167,
                167692, 193385, 226527, 282957, 333586, 373199, 383508, 397999,
                399337, 404554, 444346, 488295, 531657, 532124, 559024, 559908,
            )
        ),
    ),
    # ... and 10 are Kragel2021Rapid pictures
    ("ieeg", "Kragel2021Rapid"): (
        "Image",
        tuple(
            f"{n:012d}"
            for n in (
                2985, 55585, 56332, 70923, 101426, 126494, 135041, 187540, 330683,
                455698,
            )
        ),
    ),
    # fmri/video (BOLD Moments): test clip 1027 is EEG Moments' training clip 0022
    ("eeg", "Gifford2026Large"): ("Video", ("0022",)),
    # fmri/image (NOD): its test images under THINGS names
    ("fmri", "Hebart2023ThingsBold"): ("Image", _NOD_IN_THINGS),
    ("fmri", "StLaurent2025Cneuromod"): ("Image", _NOD_IN_THINGS),
    **dict.fromkeys(
        (
            ("eeg", "Grootswagers2022Human"),
            ("eeg", "Gifford2022Large"),
            ("meg", "Hebart2023ThingsMeg"),
        ),
        ("Image", _NOD_IN_THINGS),
    ),
    # meg/video (HAD, split by action class): three test clips are also
    # shown under a training class (the same footage)
    **dict.fromkeys(
        (
            ("fmri", "Zhou2023Large"),
            ("eeg", "Zhang2026LargeEeg"),
            ("meg", "Zhang2026LargeMeg"),
        ),
        (
            "Video",
            (
                "v_Making a lemonade_id_VFvik_THcNQ_start_13.0_label_1",
                "v_Using parallel bars_id_gZclL45Ww-Y_start_11.0_label_1",
                "v_Using uneven bars_id_yw5mZLZHNOk_start_53.5_label_1",
            ),
        ),
    ),
}  # fmt: skip


#: The segment settings of a NeuralBench task, with their defaults
SEGMENTS = {
    key: Data.model_fields[key].default
    for key in ("start", "duration", "stride", "stride_drop_incomplete")
}


@functools.cache
def neuralbench_datasets(device: str) -> tuple[tuple[str, str], ...]:
    """The NeuralBench primary datasets of ``device``, ``(task, study)``: the primary
    dataset of each validated task, not its ``datasets/`` variants nor the unvalidated
    ``_`` tasks. A dataset pooling studies (``ConcatStudies``) gives one entry per
    study."""
    out = []
    for task in sorted(registry.TASKS[device]):
        source = neuralbench_data(device, task)["study"]["source"]
        out.extend((task, s["name"]) for s in registry.source_studies(source))
    return tuple(out)


def neuralbench_data(device: str, task: str) -> ConfDict:
    """``data`` of a NeuralBench task config, without its base defaults (which need a
    NeuralBench user config)."""
    path = registry._resolve_task_dir(device, task) / "config.yaml"
    return ConfDict(registry.load_yaml_config(path, safe=True))["data"]


def _study_source(data: tp.Mapping[str, tp.Any], study: str | None) -> dict[str, tp.Any]:
    """The source of ``study`` in the NeuralBench task ``data``: its ``study.source``,
    or the pooled study of that name (``ConcatStudies``)."""
    sources = registry.source_studies(data["study"]["source"])
    if len(sources) == 1:
        return sources[0]
    return next(s for s in sources if s["name"] == study)


def split_steps(
    data: tp.Mapping[str, tp.Any], study: str | None = None
) -> dict[str, tp.Any]:
    """The steps of the NeuralBench task ``data`` (:func:`neuralbench_data`) that
    define its split, its ``split`` step included, after the source query of
    ``study`` (needed for a task pooling studies: the steps run on its events)."""
    chain = dict(data["study"])
    chain.pop("source")
    source = _study_source(data, study)
    names = list(chain)
    steps = {key: chain[key] for key in names[: names.index("split") + 1]}
    if source.get("query"):
        steps = {
            "source_query": {"name": "QueryEvents", "query": source["query"]},
            **steps,
        }
    return steps


#: Participant columns that make a ``PredefinedSplit`` test query a split by participant:
#: the HCP-YA family groups. Such datasets hold out every recording of their test
#: participants.
PARTICIPANT_COLUMNS = ("family_group",)


def _splits_participants(split: dict) -> bool:
    """Whether ``split`` holds out whole participants (all their recordings)."""
    if split["name"] == "DeterministicSplit":  # by ex_name (Mai2024): test stimuli
        return split.get("split_by") == "subject"
    query = split.get("test_split_query") or ""
    return split["name"] == "PredefinedSplit" and any(
        c in query for c in PARTICIPANT_COLUMNS
    )


def _by_participant(split: dict) -> bool:
    """Whether ``split`` puts a participant in the same split in every study."""
    if split["name"] == "DeterministicSplit":
        return split.get("split_by") == "subject" and bool(split.get("remove_regex"))
    return split["name"] == "PredefinedSplit" and bool(split.get("test_split_query"))


def _mark(
    data: tp.Mapping[str, tp.Any],
    name: str,
    windows: bool,
    offset: float,
) -> dict[str, tp.Any]:
    """``MarkTestStimuli`` of the NeuralBench task ``data`` (its split steps and trigger;
    with ``windows``, its segments, shifted by its neuro offset minus ``offset``)."""
    mark = {
        "name": "MarkTestStimuli",
        "steps": split_steps(data, name),
        "trigger": data["trigger_event_type"],
        **({"match": MATCH[name]} if name in MATCH else {}),
    }
    if windows:  # the segments of the task, with neuralbench's Data defaults
        segments = {k: data.get(k, SEGMENTS[k]) for k in SEGMENTS}
        shift = float((data.get("neuro") or {}).get("offset") or 0.0) - offset
        mark.update(
            window=(segments.pop("start") + shift, segments.pop("duration")),
            **segments,
        )
    return mark


def _by_trigger(label: str, mark: dict[str, tp.Any]) -> dict[str, dict[str, tp.Any]]:
    """``{label: mark}``, or one mark per trigger type (e.g. reaction_time's Image and
    Stimulus)."""
    if isinstance(mark["trigger"], str):
        return {label: mark}
    return {f"{label}_{t}": {**mark, "trigger": t} for t in mark["trigger"]}


def task_source(
    data: tp.Mapping[str, tp.Any], study: str | None = None
) -> dict[str, tp.Any]:
    """How the NeuralBench task ``data`` loads ``study`` (its only one by default):
    the settings of its source that differ from the study class's defaults (e.g.
    ``version``), but its name, path and ``query`` (a step of :func:`split_steps`)."""
    source = _study_source(data, study)
    fields = ns.Study.catalog()[source.pop("name")].model_fields
    return {
        key: value
        for key, value in source.items()
        if key not in ("path", "query", "infra")
        and (key not in fields or value != fields[key].default)
    }


def sibling_steps(
    device: str, name: str, windows: bool = False, offset: float = 0.0
) -> dict[str, dict[str, tp.Any]]:
    """One ``MarkSiblingTest`` per NeuralBench dataset of the :data:`SIBLINGS` of study
    ``name`` (``device``), each running its task's split on the sibling's events. As
    ``mark_participants``, a split assigning participants on their own (by ID, by HCP
    family) runs alone, on the sibling's recordings, once per sibling: it holds out every
    test participant, those the tasks' filters drop included."""
    steps: dict[str, dict[str, tp.Any]] = {}
    catalog = ns.Study.catalog()
    for sibling in SIBLINGS.get((device, name), ()):
        sib = dict(sibling)
        sib_device, sib_study = sib.pop("device"), sib.pop("study")
        if sib_study not in catalog:  # no loader installed: not in NeuralBench either
            LOGGER.info("%s: sibling %s is not installed, skipped", name, sib_study)
            continue
        suffix = f"_{sib.pop('label')}" if "label" in sib else ""
        base = {"study": sib_study, "path": config_utils.DATADIR, **sib}
        for task, study in neuralbench_datasets(sib_device):
            if study != sib_study:
                continue
            data = neuralbench_data(sib_device, task)
            source = task_source(data, sib_study)
            options = {**base, **({"source": source} if source else {})}
            split = dict(data["study"]["split"])
            if _splits_participants(split) and sib.get("participants", True):
                label = f"mark_{sib_device}_participants_{sib_study}{suffix}"
                mark = {
                    "name": "MarkSiblingTest",
                    "steps": {"split": split},
                    "trigger": sib_device.capitalize(),  # the recordings: Meg, Fmri
                    **copy.deepcopy(options),
                }
                if label in steps and steps[label] != mark:
                    msg = (
                        f"Different participant splits or sources for sibling {sib_study}"
                    )
                    raise ValueError(f"{msg}: {steps[label]['steps']}, {split}")
                steps[label] = mark
                continue
            mark = _mark(data, sib_study, windows, offset)
            mark.update(name="MarkSiblingTest", **copy.deepcopy(options))
            steps.update(
                _by_trigger(f"mark_{sib_device}_{task}_{sib_study}{suffix}", mark)
            )
    return steps


#: The steps marking what a NeuralBench split holds out (options updated together)
MARKS = ("MarkTestStimuli", "MarkSiblingTest")


def neuralbench_test_steps(
    device: str,
    name: str,
    windows: bool = False,
    offset: float = 0.0,
) -> dict:
    """Steps removing what the NeuralBench test splits of ``device`` hold out from
    study ``name`` (test stimuli, or test subjects), then one ``QueryEvents``.

    - Each dataset on the study gets one ``MarkTestStimuli``, running the steps
      that define its split.
    - Datasets split by participant ID (``DeterministicSplit`` by subject), and
      studies of ``SHARED_PARTICIPANTS``, instead get one ``mark_participants``
      running the split alone: it holds out every test participant of the dataset,
      including recordings that a task's filters drop entirely.
    - A dataset triggering on several event types gets one mark per type.
    - ``windows`` also holds out the recordings around the test stimuli: each
      ``MarkTestStimuli`` gets its task's segment ``window`` and ``stride`` (for
      ``PretrainSpans``), shifted by the task's neuro offset minus ``offset``, the
      pretraining extractor's.
    - The :data:`SIBLINGS` of the study add their ``MarkSiblingTest`` steps
      (:func:`sibling_steps`), and its ``SHARED_TEST_STIMULI`` one
      ``mark_shared_test_stimuli``.
    """
    trigger = device.capitalize()  # the recording events: Meg, Eeg
    datasets = neuralbench_datasets(device)
    steps: dict = {}
    participant_splits = []
    if name in SHARED_PARTICIPANTS:
        sibling = SHARED_PARTICIPANTS[name]
        task = next((t for t, x in datasets if x == sibling), None)
        if task is not None:
            split = dict(neuralbench_data(device, task)["study"]["split"])
            if not _by_participant(split):
                msg = f"{name} shares participants with {sibling}, whose split does "
                raise ValueError(msg + f"not assign participants on their own: {split}")
            participant_splits.append(split)
    for task, study in datasets:
        if study != name:
            continue
        data = neuralbench_data(device, task)
        split = data["study"]["split"]
        if _splits_participants(split):
            participant_splits.append(dict(split))
            continue
        steps.update(
            _by_trigger(f"mark_{task}_default", _mark(data, name, windows, offset))
        )
    if participant_splits:
        if any(split != participant_splits[0] for split in participant_splits):
            raise ValueError(
                f"Different participant splits for {name}: {participant_splits}"
            )
        steps["mark_participants"] = {
            "name": "MarkTestStimuli",
            "steps": {"split": participant_splits[0]},
            "trigger": trigger,
        }
    steps.update(sibling_steps(device, name, windows=windows, offset=offset))
    if (device, name) in SHARED_TEST_STIMULI:
        kind, stems = SHARED_TEST_STIMULI[device, name]
        steps["mark_shared_test_stimuli"] = {
            "name": "MarkTestStimuli",
            "steps": {"split": {"name": "StemSplit", "stems": stems}},
            "trigger": kind,
        }
    for step in steps.values():  # each split on the events as the study gives them
        step["uncut"] = True
    if steps:
        steps["remove_neuralbench_test"] = {
            "name": "QueryEvents",
            "query": "neuralbench_split != 'test'",
        }
    return steps


def study_chain(
    device: str,
    name: str,
    *,
    query: str | None = None,
    path: str | None = None,
    holdout: bool = True,
    words: bool = False,
    steps: dict[str, dict] | None = None,
    drop_phonemes: bool = False,
    windows: bool = False,
    holdout_valid: bool = False,
    pretrain_spans: dict[str, tp.Any] | None = None,
    offset: float = 0.0,
    **study: tp.Any,
) -> dict[str, tp.Any]:
    """Chain of study ``name`` for ``device``, each step cached:

    - the preset study, updated with ``query``, ``path`` (default ``DATADIR``) and
      ``study``;
    - with ``holdout``, what the NeuralBench test splits of ``device`` hold out is
      removed (``windows``, ``offset`` (the pretraining extractor's),
      ``holdout_valid``: see :func:`neuralbench_test_steps` and ``MarkTestStimuli``);
    - with ``words``, each Text becomes one ``AlignedText`` of its remaining words;
    - then ``steps``, the phones dropped with ``drop_phonemes`` (no extractor reads
      them), a split by recording and, with ``pretrain_spans``, ``PretrainSpans``.
    """
    cached = {"backend": "Cached", "folder": config_utils.CACHEDIR}
    path = config_utils.DATADIR if path is None else path
    chain: dict[str, tp.Any] = {
        "study": config_utils.presets().study(
            name, path=path, query=query, **study, infra=cached
        )
    }
    if holdout:
        holdout_steps = neuralbench_test_steps(
            device, name, windows=windows, offset=offset
        )
        for step in holdout_steps.values():
            if holdout_valid and step["name"] in MARKS:
                step["holdout_valid"] = True
        chain.update(holdout_steps)
    if words:
        chain["addalignedtexts"] = {"name": "AddAlignedTexts", "drop_words": True}
    chain.update(steps or {})
    if drop_phonemes:
        chain["drop_phonemes"] = {"name": "QueryEvents", "query": "type != 'Phoneme'"}
    chain["split"] = {
        "name": "SplitEvents",
        "split_by": "timeline",
        "event_types": [device.capitalize()],
        "ratios": {"train": 0.95, "val": 0.05},
        "infra": {**cached, "mode": "retry"},
    }
    if pretrain_spans is not None:
        chain["pretrain_spans"] = {"name": "PretrainSpans", **pretrain_spans}
    return {"name": "Chain", "steps": chain}
