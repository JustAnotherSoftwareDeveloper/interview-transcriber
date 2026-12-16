"""Unit tests for word-to-speaker alignment, smoothing, turn merging, and naming."""

from __future__ import annotations

import pytest

from interview_transcriber.pipeline.alignment import (
    apply_speaker_names,
    assign_speakers_to_words,
    join_words_text,
    merge_speaker_turns,
    smooth_speaker_islands,
    summarize_speakers,
)
from interview_transcriber.pipeline.models import (
    LabeledWord,
    RawSegment,
    SpeakerSpan,
    Word,
)


@pytest.mark.unit
def test_assign_speakers_uses_max_overlap_and_nearest_gap_fallback() -> None:
    segments = (
        RawSegment(
            text="Hello there friend",
            start=0.0,
            end=5.0,
            words=(
                Word("Hello", 0.1, 0.9),
                Word(
                    "there", 1.1, 1.3
                ),  # inside gap between 1.0 and 2.0 (closer to 1.0)
                Word("friend", 2.1, 3.0),
            ),
        ),
    )
    spans = (
        SpeakerSpan("SPEAKER_00", 0.0, 1.0),
        SpeakerSpan("SPEAKER_01", 2.0, 4.0),
    )

    labeled = assign_speakers_to_words(segments, spans)

    assert [(item.speaker, item.word.text) for item in labeled] == [
        ("SPEAKER_00", "Hello"),
        ("SPEAKER_00", "there"),
        ("SPEAKER_01", "friend"),
    ]


@pytest.mark.unit
def test_assign_speakers_sums_fragmented_spans_per_speaker() -> None:
    segments = (
        RawSegment(
            text="together",
            start=0.0,
            end=1.0,
            words=(Word("together", 0.0, 1.0),),
        ),
    )
    spans = (
        SpeakerSpan("SPEAKER_00", 0.0, 0.35),
        SpeakerSpan("SPEAKER_01", 0.35, 0.70),
        SpeakerSpan("SPEAKER_00", 0.70, 1.0),
    )

    labeled = assign_speakers_to_words(segments, spans)

    assert labeled[0].speaker == "SPEAKER_00"


@pytest.mark.unit
def test_assign_speakers_defaults_to_single_speaker_when_no_spans() -> None:
    segments = (RawSegment(text="Solo narration.", start=0.0, end=2.0),)

    labeled = assign_speakers_to_words(segments, ())

    assert len(labeled) == 1
    assert labeled[0].speaker == "SPEAKER_00"
    assert labeled[0].word.text == "Solo narration."


@pytest.mark.unit
def test_join_words_text_attaches_punctuation_contractions_and_hyphens() -> None:
    words = (
        Word(" We", 0.0, 0.2),
        Word(" didn", 0.2, 0.4),
        Word("'t", 0.4, 0.5),
        Word(" risk", 0.5, 0.7),
        Word(" well", 0.7, 0.9),
        Word("-being", 0.9, 1.1),
        Word(",", 1.1, 1.2),
        Word(" 50", 1.2, 1.4),
        Word("-50", 1.4, 1.6),
        Word(" -", 1.6, 1.7),
        Word(" right", 1.7, 1.9),
        Word("?", 1.9, 2.0),
    )

    assert join_words_text(words) == "We didn't risk well-being, 50-50 - right?"


@pytest.mark.unit
def test_smooth_speaker_islands_fixes_mid_sentence_flicker_but_keeps_backchannels() -> (
    None
):
    mid_sentence = (
        LabeledWord("SPEAKER_00", Word("And", 0.0, 0.2)),
        LabeledWord("SPEAKER_01", Word("when", 0.22, 0.45)),
        LabeledWord("SPEAKER_00", Word("did", 0.48, 0.7)),
    )
    smoothed = smooth_speaker_islands(mid_sentence)
    assert [item.speaker for item in smoothed] == [
        "SPEAKER_00",
        "SPEAKER_00",
        "SPEAKER_00",
    ]

    backchannel = (
        LabeledWord("SPEAKER_00", Word("yes.", 0.0, 0.3)),
        LabeledWord("SPEAKER_01", Word("Yeah.", 0.4, 0.6)),
        LabeledWord("SPEAKER_00", Word("Then", 0.7, 0.9)),
    )
    preserved = smooth_speaker_islands(backchannel)
    assert [item.speaker for item in preserved] == [
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_00",
    ]


@pytest.mark.unit
def test_merge_speaker_turns_respects_merge_gap_and_speaker_changes() -> None:
    segments = (
        RawSegment(
            text="First sentence. Second sentence.",
            start=0.0,
            end=5.0,
            words=(
                Word("First", 0.0, 0.5),
                Word("sentence.", 0.6, 1.0),
                Word("Second", 1.8, 2.2),  # 0.8s gap -> merges (<= 1.5s)
                Word("sentence.", 2.3, 2.7),
                Word("Later.", 5.0, 5.5),  # 2.3s gap -> new paragraph (> 1.5s)
            ),
        ),
    )
    spans = (SpeakerSpan("SPEAKER_00", 0.0, 6.0),)
    labeled = assign_speakers_to_words(segments, spans)

    turns = merge_speaker_turns(labeled, merge_gap_seconds=1.5)

    assert len(turns) == 2
    assert turns[0].text == "First sentence. Second sentence."
    assert turns[1].text == "Later."


@pytest.mark.unit
def test_apply_speaker_names_supports_ordered_names_and_explicit_map() -> None:
    segments = (
        RawSegment(
            text="Question Answer",
            start=0.0,
            end=4.0,
            words=(Word("Question", 0.0, 1.0), Word("Answer", 2.0, 3.0)),
        ),
    )
    spans = (
        SpeakerSpan("SPEAKER_01", 0.0, 1.5),
        SpeakerSpan("SPEAKER_00", 1.8, 3.5),
    )
    turns = merge_speaker_turns(assign_speakers_to_words(segments, spans))

    named, mapping = apply_speaker_names(
        turns,
        speaker_names=("Interviewer", "Guest"),
    )
    assert [t.speaker for t in named] == ["Interviewer", "Guest"]
    assert mapping == (("SPEAKER_01", "Interviewer"), ("SPEAKER_00", "Guest"))

    overridden, _ = apply_speaker_names(
        named,
        speaker_map=(("Guest", "Dr. Smith"),),
    )
    assert [t.speaker for t in overridden] == ["Interviewer", "Dr. Smith"]


@pytest.mark.unit
def test_summarize_speakers_prefers_substantive_quotes() -> None:
    segments = (
        RawSegment(
            text="Yeah. Here is a much longer story about growing up in the city.",
            start=0.0,
            end=10.0,
            words=(
                Word("Yeah.", 0.0, 0.5),
                Word("Here", 3.0, 3.4),
                Word("is", 3.4, 3.6),
                Word("a", 3.6, 3.7),
                Word("much", 3.7, 4.0),
                Word("longer", 4.0, 4.4),
                Word("story", 4.4, 4.8),
                Word("about", 4.8, 5.1),
                Word("growing", 5.1, 5.5),
                Word("up", 5.5, 5.7),
                Word("in", 5.7, 5.9),
                Word("the", 5.9, 6.1),
                Word("city.", 6.1, 6.6),
            ),
        ),
    )
    turns = merge_speaker_turns(
        assign_speakers_to_words(segments, (SpeakerSpan("SPEAKER_00", 0.0, 10.0),)),
        merge_gap_seconds=1.5,
    )

    summaries = summarize_speakers(turns, max_quotes=1)

    assert len(summaries) == 1
    assert summaries[0].turn_count == 2
    assert summaries[0].sample_quotes[0][1].startswith("Here is a much longer story")
