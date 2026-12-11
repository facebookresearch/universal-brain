# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import exca
import numpy as np
import pandas as pd
import pytest
from neuralset.events.transforms import AddAlignedTexts
from scipy.io import wavfile

from . import config_utils, transforms
from .neuralbench_holdout import neuralbench_test_steps


def test_mark_test_stimuli_with_a_recomputed_key() -> None:
    rows = [dict(type="Eeg", start=0.0, duration=100.0, timeline=t) for t in "ab"]
    for timeline, order in (("a", range(20)), ("b", range(19, -1, -1))):
        rows += [
            dict(type="Word", start=float(i), duration=0.5, timeline=timeline,
                 text=f"w{s}", sentence=f"s{s:02d}", sequence_id=i)
            for i, s in enumerate(order)
        ]  # fmt: skip
    events = pd.DataFrame(rows).assign(subject="Test2025/0", study="Nieuwland2018Large")
    steps = {
        "preprocess_text": {"name": "TextPreprocessor", "neuro_event_type": "Eeg"},
        "split": {"name": "SklearnSplit", "split_by": "sequence_id"},
    }
    out = transforms.MarkTestStimuli(steps=steps, trigger="Word")(events)
    words = out.loc[(out.type == "Word") & (out.neuralbench_split == "test")]
    test = set(words.sentence)
    assert 0 < len(test) < 20
    assert set(zip(words.timeline, words.sentence)) == {
        (t, s) for t in "ab" for s in test
    }, "whole sentences in both timelines, whatever their per-timeline sequence_id"


def test_mark_test_stimuli_with_triggers_of_the_steps() -> None:
    rows = [
        dict(type="Ieeg", start=0.0, duration=20.0),
        dict(type="Text", start=0.0, duration=10.0, text="a b"),
        dict(type="Text", start=10.0, duration=10.0, text="c d"),
        dict(type="Image", start=5.0, duration=0.5, filepath="a.png"),
        dict(type="Image", start=15.0, duration=0.5, filepath="b.png"),
    ]
    events = pd.DataFrame(rows).assign(
        timeline="a", subject="Test2025/0", study="Test2025", language="english"
    )
    steps = {
        "words": {"name": "EventsToWords", "query": "type == 'Text'"},
        "split": {
            "name": "CreateColumn",
            "column": "split",
            "default_value": "train",
            "query_row": "type == 'Word' and start >= 10",
            "query_value": "test",
        },
    }
    out = transforms.MarkTestStimuli(steps=steps, trigger="Word")(events)
    assert len(out) == len(events)
    test = out.loc[out.neuralbench_split == "test"]
    assert test[["type", "filepath"]].to_numpy().tolist() == [["Image", "b.png"]], (
        "the image within the test words"
    )


def test_mark_test_stimuli_cuts_the_audio(tmp_path) -> None:
    filepath = tmp_path / "a.wav"
    wavfile.write(filepath, 1000, np.zeros(20000, dtype=np.float32))
    rows = [
        dict(type="Ieeg", start=0.0, duration=20.0),
        dict(type="Audio", start=0.0, duration=20.0, filepath=str(filepath)),
    ]
    rows += [
        dict(type="Word", start=s, duration=1.0, text=f"w{s:g}")
        for s in (1.0, 6.0, 11.0, 16.0)
    ]
    events = pd.DataFrame(rows).assign(
        timeline="a", subject="Test2025/0", study="Test2025", language="english"
    )
    steps = {
        "split": {
            "name": "CreateColumn",
            "column": "split",
            "default_value": "train",
            "query_row": "type == 'Word' and start >= 10",
            "query_value": "test",
        }
    }
    out = transforms.MarkTestStimuli(steps=steps, trigger="Word")(events)
    assert "split" not in out.columns, "left for the pretraining split"
    audio = out.loc[out.type == "Audio"].sort_values("start")
    assert audio.start.tolist() == [0.0, 9.0]
    assert audio.offset.tolist() == [0.0, 9.0]
    assert audio.neuralbench_split.tolist()[1] == "test"
    # columns the steps create stay out of the cut events, so that the next mark of
    # a chain can create them again (the MEG-MASC tasks' audio_file)
    keyed = {
        "key": {
            "name": "CreateColumn",
            "column": "key",
            "query_row": "type == 'Word'",
            "query_column_name": "text",
        },
        **steps,
    }
    out = transforms.MarkTestStimuli(steps=keyed, trigger="Word")(events)
    assert not {"key", "_row"} & set(out.columns)
    transforms.MarkTestStimuli(steps=keyed, trigger="Word")(out)


def test_mark_test_stimuli_keeps_the_recordings_of_a_test_key() -> None:
    rows = []
    for i in range(8):
        movie = dict(timeline=f"t{i}", movie_id=f"m{i}")
        rows += [
            dict(movie, type="Ieeg", start=0.0, duration=10.0),
            dict(movie, type="Video", start=0.0, duration=10.0, filepath=f"m{i}.mp4"),
        ]
    events = pd.DataFrame(rows).assign(subject="Test2025/0", study="Test2025")
    steps = {"split": {"name": "SklearnSplit", "split_by": "movie_id"}}
    out = transforms.MarkTestStimuli(steps=steps, trigger="Video")(events)
    test = out.loc[out.neuralbench_split == "test"]
    assert 0 < len(test) < 8
    assert set(test.type) == {"Video"}, "the recordings carrying a test key stay"


def test_mark_test_stimuli_windows_and_pretrain_spans() -> None:
    rows = [dict(type="Eeg", start=0.0, duration=100.0, timeline="a")]
    rows += [
        dict(type="Image", start=10.0 * i, duration=0.5, timeline="a",
             filepath=f"im{i}.png", split="test" if i in (3, 7) else "train")
        for i in range(1, 10)
    ]  # fmt: skip
    events = pd.DataFrame(rows).assign(subject="Test2025/0", study="Test2025")
    steps = {"split": {"name": "QueryEvents", "query": "type == type"}}
    out = transforms.MarkTestStimuli(steps=steps, trigger="Image", window=(-0.2, 1.0))(
        events
    )
    windows = out.loc[out.type == "TestWindow"]
    assert windows.start.tolist() == [29.8, 69.8]
    assert windows.duration.tolist() == [1.0, 1.0]
    assert windows.neuralbench_split.isna().all()  # kept by the removal query
    long = transforms.MarkTestStimuli(steps=steps, trigger="Image", window=(-0.2, 0.5))(
        events.assign(duration=np.where(events.type == "Image", 2.0, 100.0))
    )
    durations = long.loc[long.type == "TestWindow", "duration"].tolist()
    assert durations == [0.5, 0.5], "segments stop at their duration, not the trigger's"
    spans = transforms.PretrainSpans(min_duration=3.0)(out.assign(split="train"))
    assert "TestWindow" not in set(spans.type)
    got = spans.loc[spans.type == "PretrainSpan", ["start", "duration"]]
    assert [tuple(r) for r in got.round(6).to_numpy()] == [
        (0.0, 29.8),
        (30.8, 39.0),
        (70.8, 29.2),
    ]
    assert (spans.loc[spans.type == "PretrainSpan", "split"] == "train").all()


def test_mark_test_stimuli_holdout_valid() -> None:
    splits = ["test", "test", "val", "val", "train", "train"]
    rows = [
        dict(type="Fmri", start=0.0, duration=100.0, timeline=f"t{i}",
             subject=f"Test2025/{i}", split=split)
        for i, split in enumerate(splits)
    ]  # fmt: skip
    events = pd.DataFrame(rows).assign(study="Test2025")
    steps = {"split": {"name": "QueryEvents", "query": "type == type"}}
    for holdout_valid, held in [(False, 2), (True, 4)]:
        out = transforms.MarkTestStimuli(
            steps=steps, trigger="Fmri", holdout_valid=holdout_valid
        )(events)
        assert (out.neuralbench_split == "test").sum() == held


def test_mark_test_stimuli_holdout_valid_keeps_within_subject_val() -> None:
    # test is split by subject, while val is split within the remaining subjects
    rows = [
        dict(type="Fmri", start=0.0, duration=10.0, timeline="t0",
             subject="Test2025/0", split="test"),
        dict(type="Fmri", start=0.0, duration=10.0, timeline="t1a",
             subject="Test2025/1", split="train"),
        dict(type="Fmri", start=10.0, duration=10.0, timeline="t1b",
             subject="Test2025/1", split="val"),
        dict(type="Fmri", start=0.0, duration=10.0, timeline="t2a",
             subject="Test2025/2", split="train"),
        dict(type="Fmri", start=10.0, duration=10.0, timeline="t2b",
             subject="Test2025/2", split="val"),
    ]  # fmt: skip
    events = pd.DataFrame(rows).assign(study="Test2025")
    steps = {"split": {"name": "QueryEvents", "query": "type == type"}}
    out = transforms.MarkTestStimuli(steps=steps, trigger="Fmri", holdout_valid=True)(
        events
    )
    marked = out.loc[out.neuralbench_split == "test"]
    assert set(marked.subject) == {"Test2025/0"}


def test_mark_test_stimuli_overlapping_test_triggers() -> None:
    # a long test trigger overlapping an intervening train trigger and shorter test one
    rows = [
        dict(type="Eeg", start=0.0, duration=120.0, split="train"),
        dict(type="Sentence", start=0.0, duration=100.0, split="test"),
        dict(type="Sentence", start=10.0, duration=10.0, split="train"),
        dict(type="Sentence", start=30.0, duration=10.0, split="test"),
        dict(type="Word", start=50.0, duration=1.0, text="inside", split="train"),
        dict(type="Word", start=110.0, duration=1.0, text="outside", split="train"),
    ]
    events = pd.DataFrame(rows).assign(
        timeline="a", subject="Test2025/0", study="Test2025"
    )
    steps = {"split": {"name": "QueryEvents", "query": "type == type"}}
    out = transforms.MarkTestStimuli(steps=steps, trigger="Sentence")(events)
    words = out.loc[out.type == "Word"].set_index("text")
    assert words.loc["inside", "neuralbench_split"] == "test"
    assert pd.isna(words.loc["outside", "neuralbench_split"])


def test_mark_test_stimuli_windows_of_strided_segments() -> None:
    rows = [dict(type="Eeg", start=0.0, duration=100.0, timeline="a")]
    rows += [
        dict(type="Sentence", start=20.0 * i, duration=8.0, timeline="a",
             text=f"s{i}", split="test" if i == 2 else "train")
        for i in range(1, 4)
    ]  # fmt: skip
    events = pd.DataFrame(rows).assign(subject="Test2025/0", study="Test2025")
    steps = {"split": {"name": "QueryEvents", "query": "type == type"}}
    kwargs: dict = dict(steps=steps, trigger="Sentence", window=(0.0, 3.0), stride=3.0)
    # 8 s sentence in 3 s segments: the last, incomplete one kept or dropped
    for drop_incomplete, stop in [(False, 49.0), (True, 46.0)]:
        out = transforms.MarkTestStimuli(
            **kwargs, stride_drop_incomplete=drop_incomplete
        )(events)
        windows = out.loc[out.type == "TestWindow"]
        assert windows.start.tolist() == [40.0]
        assert (windows.start + windows.duration).tolist() == [stop]


def test_pretrain_spans_without_test_windows() -> None:
    events = pd.DataFrame(
        [
            dict(type="Eeg", start=0.0, duration=40.0, timeline="a"),
            dict(type="Eeg", start=0.0, duration=20.0, timeline="b"),  # too short
        ]
    ).assign(subject="Test2025/0", study="Test2025")
    spans = transforms.PretrainSpans(min_recording=33.0)(events)
    got = spans.loc[spans.type == "PretrainSpan"]
    assert got.timeline.tolist() == ["a"]
    assert got[["start", "duration"]].to_numpy().tolist() == [[0.0, 40.0]]


def test_exclude_spans() -> None:
    # a 10 s artifact, then a discontinuity marked by a zero-duration artifact
    ieeg = dict(type="Ieeg", start=0.0, duration=60.0, frequency=100.0)
    events = pd.DataFrame(
        [
            dict(ieeg, timeline="a", filepath="a.fif"),
            dict(type="Artifact", start=20.0, duration=10.0, timeline="a"),
            dict(type="Artifact", start=45.0, duration=0.0, timeline="a"),
            dict(ieeg, timeline="b", filepath="b.fif"),  # no artifact
        ]
    ).assign(subject="Test2025/0", study="Test2025")
    out = transforms.ExcludeSpans(event_type="Ieeg", query="type == 'Artifact'")(events)
    ieeg = out.loc[out.type == "Ieeg"].sort_values(["timeline", "start"])
    assert ieeg[["timeline", "start", "duration"]].to_numpy().tolist() == [
        ["a", 0.0, 20.0],
        ["a", 30.0, 15.0],
        ["a", 45.0, 15.0],
        ["b", 0.0, 60.0],
    ]
    assert ieeg.offset.tolist()[:3] == [0.0, 30.0, 45.0]  # read from the file


def test_exclude_spans_keeps_channel_scoped_artifacts() -> None:
    ieeg = dict(type="Ieeg", start=0.0, duration=60.0, frequency=100.0)
    events = pd.DataFrame(
        [
            dict(ieeg, timeline="a", filepath="a.fif"),
            dict(type="Artifact", start=20.0, duration=10.0, timeline="a"),
            # one electrode's artifact: the other channels stay usable
            dict(type="Artifact", start=40.0, duration=10.0, timeline="a", channel="G1"),
        ]
    ).assign(subject="Test2025/0", study="Test2025")
    step = transforms.ExcludeSpans(
        event_type="Ieeg", query="type == 'Artifact'", channel_field="channel"
    )
    out = step(events)
    ieeg = out.loc[out.type == "Ieeg"].sort_values("start")
    assert ieeg[["start", "duration"]].to_numpy().tolist() == [[0.0, 20.0], [30.0, 30.0]]


def test_events_to_words_lets_word_lists_get_texts() -> None:
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("en_core_web_lg"):
        pytest.skip("needs spaCy's en_core_web_lg")
    # a word list then an arithmetic distractor, as in a free-recall task
    words = [
        dict(type="Word", start=float(k), duration=0.5, text=w)
        for k, w in enumerate(["apple", "river"])
    ]
    problem = dict(type="Text", start=3.0, duration=2.0, text="3 + 4 + 5")
    # the object to find in a navigation trial
    trial = dict(type="Stimulus", start=6.0, duration=2.0, modality="visual")
    events = pd.DataFrame([*words, problem, {**trial, "object_name": "toy duck"}]).assign(
        timeline="a", subject="Test2025/0", study="Test2025", language="english"
    )
    events = transforms.EventsToWords(query="type == 'Text'", modality="read", drop=True)(
        events
    )
    events = transforms.EventsToWords(query="type == 'Stimulus'", field="object_name")(
        events
    )
    added = events.loc[events.type == "Word"].iloc[2:]
    assert added[["text", "modality"]].fillna("").to_numpy().tolist() == [
        ["3 + 4 + 5", "read"],
        ["toy duck", ""],
    ]
    out = AddAlignedTexts(drop_words=True)(events)
    (aligned,) = out.loc[out.type == "AlignedText"].itertuples()
    assert aligned.word_starts.tolist() == [0.0, 1.0, 3.0, 6.0], aligned.text


def test_neuralbench_test_steps_pass_the_segment_windows() -> None:
    steps = neuralbench_test_steps("eeg", "Hollenstein2018Zuco", windows=True)
    assert steps["mark_sentence_default"]["window"] == (0.0, 3.0)
    assert steps["mark_sentence_default"]["stride"] == 3.0
    assert not steps["mark_sentence_default"]["stride_drop_incomplete"]
    steps = neuralbench_test_steps("eeg", "Hollenstein2018Zuco")
    assert "window" not in steps["mark_sentence_default"], "off by default: same uids"
    assert "stride" not in steps["mark_sentence_default"]
    # NeuralBench reads fMRI 2 s after a segment, pretraining 5 s
    steps = neuralbench_test_steps("fmri", "Lahner2024Modeling", windows=True, offset=5.0)
    assert steps["mark_video_default"]["window"] == (-3.0, 7.0)


def test_mark_test_stimuli_cuts_a_chunked_trigger(tmp_path) -> None:
    # a task chunking the stimulus it splits (e.g. the pose tasks' Kinematics): the
    # trigger is also an event to cut at the test chunks
    filepath = tmp_path / "a.wav"
    wavfile.write(filepath, 1000, np.zeros(100_000, dtype=np.float32))
    rows = [
        dict(type="Ieeg", start=0.0, duration=100.0, split="train"),
        dict(type="Audio", start=0.0, duration=100.0, filepath=str(filepath)),
    ]
    events = pd.DataFrame(rows).assign(
        timeline="a", subject="Test2025/0", study="Test2025"
    )
    steps = {
        "chunk": {"name": "ChunkEvents", "event_type_to_chunk": "Audio",
                  "max_duration": 10.0},
        "split": {"name": "ChronologicalSplit", "event_type": "Audio",
                  "group_by": "timeline", "valid_split_ratio": 0.2,
                  "test_split_ratio": 0.2},
    }  # fmt: skip
    out = transforms.MarkTestStimuli(
        steps=steps, trigger="Audio", splittable=("Audio",), window=(0.0, None)
    )(events)
    test = out.loc[(out.type == "Audio") & (out.neuralbench_split == "test")]
    windows = out.loc[out.type == "TestWindow"]
    assert test.duration.sum() == windows.duration.sum() == 20.0
    # a later mark whose split key holds the timeline keeps the earlier windows
    split_by_timeline = {"split": {"name": "QueryEvents", "query": "type == type"}}
    later = transforms.MarkTestStimuli(
        steps=split_by_timeline, trigger="Ieeg", match=("timeline",)
    )(out.assign(split=np.where(out.type == "Ieeg", "test", "train")))
    assert (later.loc[later.type == "TestWindow", "neuralbench_split"].isna()).all()


class _FakeStudy:
    def __init__(
        self, name: str, path: str, version: str | None = None, **config: tp.Any
    ) -> None:
        default, self.subjects = _FAKE_STUDIES[name]
        self.version = default if version is None else version

    def iter_timelines(self):
        return ({"subject": subject} for subject in self.subjects)


_FAKE_STUDIES = {"Tuab": ("", ["x"]), "Tuev": ("v3", ["y"]), "Sib2025": ("", [])}


def test_drop_shared_subjects_is_keyed_on_the_study_versions(monkeypatch) -> None:
    monkeypatch.setattr(transforms.ns, "Study", _FakeStudy)
    events = pd.DataFrame(
        dict(type="Eeg", start=0.0, duration=1.0, timeline=list("abc"),
             subject=["Tueg/x", "Tueg/y", "Tueg/z"])
    )  # fmt: skip
    drop = transforms.DropSharedSubjects(studies=("Tuab", "Tuev"), path="")
    assert drop(events).timeline.tolist() == ["c"]
    assert drop.study_versions == {"Tuab": "", "Tuev": "v3"}

    def uid() -> str:
        step = transforms.DropSharedSubjects(studies=("Tuab", "Tuev"), path="")
        return exca.ConfDict.from_model(step, uid=True, exclude_defaults=True).to_uid()

    before = uid()
    # e.g. Tuev reporting other subject IDs: the cached steps after it are not reused
    monkeypatch.setitem(_FAKE_STUDIES, "Tuev", ("v4", ["y"]))
    assert uid() != before


def test_pretrain_spans_type_column() -> None:
    events = pd.DataFrame(
        [
            dict(type="Meg", start=0.0, duration=20.0, timeline="a"),
            dict(type="TestWindow", start=5.0, duration=2.0, timeline="a"),
        ]
    )
    out = transforms.PretrainSpans(event_type="Meg", type_column="device")(events)
    spans = out.loc[out.type == "PretrainSpan"]
    assert spans.device.tolist() == ["Meg", "Meg"]
    assert "TestWindow" not in set(out.type)


def _sibling_events(
    subjects: list[str], study: str, trigger: str = "Stimulus"
) -> pd.DataFrame:
    rows = []
    for subject in subjects:
        timeline = f"{study}:subject={subject}"
        rows.append(
            dict(
                type="Meg",
                start=0.0,
                duration=100.0,
                timeline=timeline,
                subject=f"{study}/{subject}",
            )
        )
        rows += [
            dict(type=trigger, start=float(10 * i), duration=1.0, timeline=timeline,
                 subject=f"{study}/{subject}", class_name=f"c{i}")
            for i in range(10)
        ]  # fmt: skip
    return pd.DataFrame(rows).assign(study=study)


def _here(
    subjects: list[str], study: str = "Here2025", recording: str = "Eeg"
) -> pd.DataFrame:
    events = _sibling_events(subjects, study, trigger="Video")
    return events.assign(type=events.type.replace({"Meg": recording}))


def _use_sibling(monkeypatch, events: pd.DataFrame) -> None:
    """``MarkSiblingTest`` of ``Sib2025`` reads ``events``, in a fresh in-process cache."""
    monkeypatch.setattr(transforms.ns, "Study", _FakeStudy)
    monkeypatch.setattr(transforms, "_SIBLING_TRIGGERS", {})
    monkeypatch.setattr(
        transforms.MarkSiblingTest, "_sibling_events", lambda self: events
    )


def test_mark_sibling_test_by_participant(monkeypatch) -> None:
    sibling = [f"{i:02d}" for i in range(1, 21)]
    _use_sibling(monkeypatch, _sibling_events(sibling, "Sib2025"))
    split = {"name": "SklearnSplit", "split_by": "subject"}
    mark = transforms.MarkSiblingTest(
        steps={"split": split}, trigger="Stimulus", study="Sib2025", path="/x",
        numeric_ids=True, holdout_valid=True,
    )  # fmt: skip
    labeled = mark.sibling_triggers()
    held = {s.split("/")[1] for s in labeled.subject[labeled.split.isin(["test", "val"])]}
    assert 0 < len(held) < 20
    here = [str(i) for i in range(1, 23)]  # zero-padding differs; 21, 22 not shared
    events = pd.concat(
        [
            _here(here),
            pd.DataFrame(
                [
                    dict(
                        type="TestWindow",
                        start=0.0,
                        duration=1.0,
                        subject="Here2025/1",
                        timeline="t",
                    )
                ]
            ),
        ]
    )
    out = mark(events)
    marked = out.loc[out.neuralbench_split == "test"]
    assert set(marked.subject.str.split("/").str[1]) == {str(int(s)) for s in held}
    assert set(marked.type) == {"Eeg", "Video"}, (
        "their recordings too, not the test windows"
    )
    no_valid = mark.model_copy(update={"holdout_valid": False})(events)
    assert no_valid.neuralbench_split.eq("test").sum() < len(marked)


def test_mark_sibling_test_holdout_valid_keeps_within_subject_val(monkeypatch) -> None:
    sibling = _sibling_events(["s0", "s1", "s2"], "Sib2025")
    sibling["split"] = "train"
    sibling.loc[sibling.subject == "Sib2025/s0", "split"] = "test"
    sibling.loc[
        sibling.subject.isin(["Sib2025/s1", "Sib2025/s2"]) & (sibling.start >= 5.0),
        "split",
    ] = "val"
    _use_sibling(monkeypatch, sibling)
    steps = {"split": {"name": "QueryEvents", "query": "type == type"}}
    mark = transforms.MarkSiblingTest(
        steps=steps, trigger="Stimulus", study="Sib2025", path="/x", holdout_valid=True
    )
    out = mark(_here(["s0", "s1", "s2"]))
    marked = out.loc[out.neuralbench_split == "test"]
    assert set(marked.subject) == {"Here2025/s0"}


def test_mark_sibling_test_with_an_id_map(monkeypatch) -> None:
    _use_sibling(monkeypatch, _sibling_events([f"S{i}" for i in range(10)], "Sib2025"))
    split = {
        "name": "SklearnSplit",
        "split_by": "subject",
        "valid_split_ratio": 0.2,
        "test_split_ratio": 0.4,
    }
    subjects = {f"S{i}": f"{i:03d}" for i in range(5)}  # S5-S9 are other persons
    mark = transforms.MarkSiblingTest(
        steps={"split": split}, trigger="Stimulus", study="Sib2025", path="/x", subjects=subjects,
    )  # fmt: skip
    labeled = mark.sibling_triggers()
    test = set(labeled.subject[labeled.split == "test"].str.split("/").str[1])
    out = mark(_here([f"{i:03d}" for i in range(10)]))
    marked = set(out.subject[out.neuralbench_split == "test"].str.split("/").str[1])
    assert marked == {subjects[s] for s in test if s in subjects}


def test_mark_sibling_test_within_participants(monkeypatch) -> None:
    _use_sibling(monkeypatch, _sibling_events(["a", "b"], "Sib2025", trigger="Video"))
    split = {
        "name": "SklearnSplit",
        "split_by": "class_name",
        "valid_split_ratio": 0.2,
        "test_split_ratio": 0.3,
    }
    mark = transforms.MarkSiblingTest(
        steps={"split": split}, trigger="Video", study="Sib2025", path="/x",
        window=(0.0, 2.0), holdout_valid=True,
    )  # fmt: skip
    labeled = mark.sibling_triggers()
    test = set(labeled.class_name[labeled.split == "test"])
    assert 0 < len(test) < 10
    out = mark(_here(["a", "c"]))  # c: not a sibling participant
    marked = out.loc[out.neuralbench_split == "test"]
    assert set(zip(marked.subject, marked.class_name)) == {
        ("Here2025/a", c) for c in test
    }
    windows = out.loc[out.type == "TestWindow"]
    assert len(windows) == len(test) and set(windows.subject) == {"Here2025/a"}
    spans = transforms.PretrainSpans(event_type="Eeg")(
        out.loc[out.neuralbench_split != "test"]
    )
    kept = spans.loc[(spans.type == "PretrainSpan") & (spans.subject == "Here2025/a")]
    assert kept.duration.sum() == pytest.approx(100.0 - 2.0 * len(test))


def test_mark_sibling_test_of_other_persons(monkeypatch) -> None:
    _use_sibling(monkeypatch, _sibling_events(["a", "b"], "Sib2025", trigger="Video"))
    split = {"name": "SklearnSplit", "split_by": "class_name", "test_split_ratio": 0.3}
    mark = transforms.MarkSiblingTest(
        steps={"split": split}, trigger="Video", study="Sib2025", path="/x",
        participants=False, window=(0.0, 2.0),
    )  # fmt: skip
    labeled = mark.sibling_triggers()
    test = set(labeled.class_name[labeled.split == "test"])
    out = mark(_here(["x", "y"]))  # other persons, the same stimuli
    marked = out.loc[out.neuralbench_split == "test"]
    assert set(marked.class_name) == test and set(marked.subject) == {
        "Here2025/x",
        "Here2025/y",
    }
    assert "TestWindow" not in set(out.type), "their recordings are not test data"


def test_mark_sibling_test_of_other_persons_split_by_participant(monkeypatch) -> None:
    sibling = _sibling_events([f"s{i}" for i in range(10)], "Sib2025", trigger="Video")
    sibling["filepath"] = [
        f"/sib/{s.split('/')[1]}_{c}.JPEG"
        for s, c in zip(sibling.subject, sibling.class_name)
    ]
    _use_sibling(monkeypatch, sibling)
    split = {"name": "SklearnSplit", "split_by": "subject", "test_split_ratio": 0.3}
    mark = transforms.MarkSiblingTest(
        steps={"split": split}, trigger="Video", study="Sib2025", path="/x",
        participants=False, key="filepath", stems=True,
    )  # fmt: skip
    labeled = mark.sibling_triggers()
    test_subject = labeled.subject[labeled.split == "test"].iloc[0].split("/")[1]
    train_subject = labeled.subject[labeled.split == "train"].iloc[0].split("/")[1]
    # other persons see 5 images of a test participant there and 5 of a training one,
    # stored under another folder and extension
    names = [f"{test_subject}_c{i}" for i in range(5)]
    names += [f"{train_subject}_c{i}" for i in range(5)]
    here = _here(["x"])
    here.loc[here.type == "Video", "filepath"] = [f"/here/{n}.png" for n in names]
    out = mark(here)
    marked = out.loc[out.neuralbench_split == "test"]
    assert set(marked.filepath) == {f"/here/{n}.png" for n in names[:5]}
    with pytest.raises(ValueError, match="key column"):
        mark.model_copy(update={"key": None})(here)


def test_stem_split_marks_shared_test_stimuli() -> None:
    events = _here(["x"])
    images = events.type == "Video"
    events.loc[images, "filepath"] = [
        f"/here/clips/{i:04d}.mp4" for i in range(images.sum())
    ]
    split = {"name": "StemSplit", "stems": ("0002", "0005")}
    out = transforms.MarkTestStimuli(steps={"split": split}, trigger="Video")(events)
    marked = out.loc[out.neuralbench_split == "test"]
    assert set(marked.filepath) == {"/here/clips/0002.mp4", "/here/clips/0005.mp4"}


def test_mark_sibling_test_is_keyed_on_the_sibling_version(monkeypatch) -> None:
    events = _sibling_events(["a", "b"], "Sib2025")
    _use_sibling(monkeypatch, events)
    loads: list[str | None] = []

    def load(self: transforms.MarkSiblingTest) -> pd.DataFrame:
        loads.append(self.study_version)
        return events

    monkeypatch.setattr(transforms.MarkSiblingTest, "_sibling_events", load)
    split = {"name": "SklearnSplit", "split_by": "class_name"}

    def mark() -> transforms.MarkSiblingTest:
        return transforms.MarkSiblingTest(
            steps={"split": split}, trigger="Stimulus", study="Sib2025", path="/x"
        )

    def uid() -> str:
        return exca.ConfDict.from_model(mark(), uid=True, exclude_defaults=True).to_uid()

    before = uid()
    mark().sibling_triggers()
    mark().sibling_triggers()
    # e.g. a version bump after a fix of the sibling's events: no stale holdout
    monkeypatch.setitem(_FAKE_STUDIES, "Sib2025", ("2", []))
    assert mark().study_version == "2" and uid() != before
    mark().sibling_triggers()
    assert loads == ["", "2"], "loaded once per sibling version"


def test_mark_sibling_test_loads_the_sibling_as_its_task(monkeypatch) -> None:
    hinss = neuralbench_test_steps("eeg", "Hinss2021Open").values()
    assert hinss and not any("source" in s for s in hinss), (
        "the class defaults: no source"
    )
    loaded: list[tuple[str | None, str | None]] = []

    class Study(_FakeStudy):
        def __init__(self, name: str, path: str, **config: tp.Any) -> None:
            super().__init__(name, path, **config)
            self.config = config

        def run(self) -> pd.DataFrame:  # the sibling's events: how they were loaded
            timelines = self.config.get("timelines") or {}
            folder = timelines.get("infra", {}).get("folder")
            loaded.append((self.config.get("version"), folder))
            return _sibling_events(["a", "b"], "Sib2025", trigger="Video")

    monkeypatch.setattr(transforms.ns, "Study", Study)
    monkeypatch.setattr(transforms, "_SIBLING_TRIGGERS", {})
    split = {"name": "SklearnSplit", "split_by": "class_name"}

    def mark(**source: str) -> transforms.MarkSiblingTest:
        return transforms.MarkSiblingTest(
            steps={"split": split}, trigger="Video", study="Sib2025", path="/x",
            source=source,
        )  # fmt: skip

    assert mark(version="1").study_version == "1" and mark().study_version == ""
    mark(version="1").sibling_triggers()
    mark(version="1").sibling_triggers()
    mark().sibling_triggers()  # another variant: loaded again, not the cached one
    assert loaded[0] == ("1", config_utils.CACHEDIR), "the version, in its own timelines"
    assert len(loaded) == 2 and loaded[1][0] is None
    assert loaded[1][1] != config_utils.CACHEDIR, "the default: the shared timelines"


def test_neuralbench_test_steps_add_the_siblings() -> None:
    steps = neuralbench_test_steps("eeg", "Shin2017OpenA", windows=True)
    siblings = [s for s in steps.values() if s["name"] == "MarkSiblingTest"]
    assert [s["study"] for s in siblings] == ["Shin2017OpenFnirs"]
    assert list(steps)[-1] == "remove_neuralbench_test"
    assert not neuralbench_test_steps("meg", "Bel2026PetitListen"), (
        "no sibling, no holdout"
    )


_POOLED_TASK = """data:
  study:
    source:
      name: ConcatStudies
      steps:
        McNabb2025Wand:
          name: McNabb2025Wand
          query: "task == 'resting'"
        Nugent2022NimhRest: {name: Nugent2022NimhRest}
    filter_sex:
      name: QueryEvents
      query: sex.notnull()
    split:
      name: PredefinedSplit
      test_split_query: "subject.str.split('/').str[1] in ['00395', 'ON33827']"
      valid_split_by: subject
  trigger_event_type: Meg
"""


def test_pooled_task_holds_out_each_study(tmp_path, monkeypatch) -> None:
    """A task pooling studies (ConcatStudies) marks its test split in each of them,
    after that study's own source query."""
    from neuralbench import registry

    from . import neuralbench_holdout as holdout

    config = tmp_path / "meg" / "pooled" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(_POOLED_TASK, "utf8")
    monkeypatch.setattr(registry, "_all_task_roots", lambda: [tmp_path])
    monkeypatch.setattr(registry, "TASKS", {"meg": ["pooled"]})
    holdout.neuralbench_datasets.cache_clear()
    try:
        assert holdout.neuralbench_datasets("meg") == (
            ("pooled", "McNabb2025Wand"),
            ("pooled", "Nugent2022NimhRest"),
        )
        wand = holdout.neuralbench_test_steps("meg", "McNabb2025Wand")
        steps = wand["mark_pooled_default"]["steps"]
        assert list(steps) == ["source_query", "filter_sex", "split"]
        assert steps["source_query"]["query"] == "task == 'resting'"
        nimh = holdout.neuralbench_test_steps("meg", "Nugent2022NimhRest")
        assert list(nimh["mark_pooled_default"]["steps"]) == ["filter_sex", "split"]
        assert "remove_neuralbench_test" in nimh
    finally:
        holdout.neuralbench_datasets.cache_clear()
