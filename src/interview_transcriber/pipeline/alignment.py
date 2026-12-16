"""Pure word-to-speaker alignment, island smoothing, turn merging, and summaries.

All functions in this module are deterministic and side-effect-free, operating
exclusively on immutable domain dataclasses so they can be tested directly
without mocks or ML backends.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from interview_transcriber.pipeline.models import (
    LabeledWord,
    SpeakerSummary,
    SpeakerTurn,
    Word,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from interview_transcriber.pipeline.models import RawSegment, SpeakerSpan

# Whisper tokenizers occasionally split contractions ("n't", "'s"), compound
# hyphen suffixes ("-being", "-hmm", "-50"), or closing punctuation into
# standalone tokens; attach these to the preceding word without a stray space.
_ATTACH_LEFT_PUNCT = re.compile(
    r"^[,.;:!?\)\]\}%']|^-[A-Za-z0-9]|^(?:n't|'s|'re|'ve|'ll|'d|'m)\b"
)
_SENTENCE_END = re.compile(r"[.?!][\"')\]]*$")
_MULTI_SPACE = re.compile(r"\s+")
DEFAULT_SPEAKER = "SPEAKER_00"


def _overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def _distance_to_span(point: float, span: SpeakerSpan) -> float:
    if span.start <= point <= span.end:
        return 0.0
    if point < span.start:
        return span.start - point
    return point - span.end


def _pick_speaker(start: float, end: float, spans: Sequence[SpeakerSpan]) -> str:
    if not spans:
        return DEFAULT_SPEAKER

    # Accumulate overlap per speaker rather than per individual span so rapid
    # back-to-back spans from the same speaker are weighted accurately.
    speaker_overlaps: dict[str, float] = {}
    for span in spans:
        ov = _overlap(start, end, span.start, span.end)
        if ov > 0.0:
            speaker_overlaps[span.speaker_id] = (
                speaker_overlaps.get(span.speaker_id, 0.0) + ov
            )

    if speaker_overlaps:
        return max(speaker_overlaps.items(), key=lambda item: item[1])[0]

    # Words near VAD boundaries can land in narrow gaps between diarizer spans;
    # fall back to whichever span boundary is closest to the word's midpoint.
    midpoint = (start + end) / 2.0
    nearest = min(spans, key=lambda s: _distance_to_span(midpoint, s))
    return nearest.speaker_id


def assign_speakers_to_words(
    segments: Sequence[RawSegment],
    spans: Sequence[SpeakerSpan],
) -> tuple[LabeledWord, ...]:
    """Assign each recognized word to the best-matching diarization speaker span.

    Matches by cumulative temporal overlap per speaker first, falling back to
    the nearest span to the word midpoint when a word falls inside an
    unattributed gap. When a segment lacks word-level timestamps, synthesizes a
    single word covering the entire segment; when ``spans`` is empty
    (single-speaker mode), assigns ``DEFAULT_SPEAKER``.

    Args:
        segments: Ordered raw ASR segments from a transcription backend.
        spans: Diarization speaker intervals, or empty when diarization is off.

    Returns:
        Ordered tuple of ``LabeledWord`` items (blank tokens excluded).
    """
    labeled: list[LabeledWord] = []
    for segment in segments:
        if segment.words:
            for word in segment.words:
                if not word.text.strip():
                    continue
                speaker = _pick_speaker(word.start, word.end, spans)
                labeled.append(LabeledWord(speaker=speaker, word=word))
        elif segment.text.strip():
            # Degrade gracefully when a backend omits per-word timestamps.
            synthetic = Word(
                text=segment.text.strip(),
                start=segment.start,
                end=segment.end,
            )
            speaker = _pick_speaker(segment.start, segment.end, spans)
            labeled.append(LabeledWord(speaker=speaker, word=synthetic))
    return tuple(labeled)


def smooth_speaker_islands(
    labeled_words: Sequence[LabeledWord],
    *,
    max_gap_seconds: float = 0.75,
) -> tuple[LabeledWord, ...]:
    """Eliminate single-word mid-sentence speaker flickers caused by boundary jitter.

    When a single word attributed to speaker B sits tightly between two words
    from speaker A with no sentence-ending punctuation on the previous or
    current word, re-attributes that word to speaker A. Genuine standalone
    backchannels such as ``"Yeah."`` or ``"Right."`` are preserved because they
    terminate with sentence punctuation or sit across wider pause gaps.

    Args:
        labeled_words: Time-ordered speaker-labeled words.
        max_gap_seconds: Maximum silence gap on each side eligible for smoothing.

    Returns:
        Smoothed tuple of ``LabeledWord`` items with identical word tokens.
    """
    if len(labeled_words) < 3:
        return tuple(labeled_words)

    smoothed = list(labeled_words)
    for idx in range(1, len(smoothed) - 1):
        prev_item = smoothed[idx - 1]
        curr_item = smoothed[idx]
        next_item = smoothed[idx + 1]
        if prev_item.speaker != next_item.speaker:
            continue
        if curr_item.speaker == prev_item.speaker:
            continue
        gap_before = curr_item.word.start - prev_item.word.end
        gap_after = next_item.word.start - curr_item.word.end
        if gap_before > max_gap_seconds or gap_after > max_gap_seconds:
            continue
        # Preserve standalone backchannels ("Yeah.", "Right?") that end or
        # follow a completed sentence.
        if _SENTENCE_END.search(prev_item.word.text.strip()):
            continue
        if _SENTENCE_END.search(curr_item.word.text.strip()):
            continue
        smoothed[idx] = LabeledWord(speaker=prev_item.speaker, word=curr_item.word)
    return tuple(smoothed)


def join_words_text(words: Sequence[Word]) -> str:
    """Join word tokens into clean prose without stray spaces before punctuation.

    Args:
        words: Ordered sequence of recognized ``Word`` tokens.

    Returns:
        Normalized prose string with collapsed whitespace.
    """
    parts: list[str] = []
    for word in words:
        token = word.text.strip()
        if not token:
            continue
        if not parts:
            parts.append(token)
        elif _ATTACH_LEFT_PUNCT.match(token):
            parts[-1] = f"{parts[-1]}{token}"
        else:
            parts.append(token)
    return _MULTI_SPACE.sub(" ", " ".join(parts)).strip()


def merge_speaker_turns(
    labeled_words: Sequence[LabeledWord],
    *,
    merge_gap_seconds: float = 1.5,
) -> tuple[SpeakerTurn, ...]:
    """Merge consecutive words from the same speaker into readable dialogue turns.

    Starts a new turn whenever the speaker changes or the silence gap between
    consecutive words exceeds ``merge_gap_seconds``.

    Args:
        labeled_words: Time-ordered speaker-labeled words.
        merge_gap_seconds: Maximum pause in seconds bridged within one turn.

    Returns:
        Ordered tuple of merged ``SpeakerTurn`` objects.
    """
    if not labeled_words:
        return ()

    turns: list[SpeakerTurn] = []
    current_speaker = labeled_words[0].speaker
    current_words: list[Word] = [labeled_words[0].word]

    for item in labeled_words[1:]:
        prev_end = current_words[-1].end
        gap = item.word.start - prev_end
        if item.speaker == current_speaker and gap <= merge_gap_seconds:
            current_words.append(item.word)
        else:
            turns.append(
                SpeakerTurn(
                    speaker=current_speaker,
                    start=current_words[0].start,
                    end=current_words[-1].end,
                    text=join_words_text(current_words),
                    words=tuple(current_words),
                )
            )
            current_speaker = item.speaker
            current_words = [item.word]

    turns.append(
        SpeakerTurn(
            speaker=current_speaker,
            start=current_words[0].start,
            end=current_words[-1].end,
            text=join_words_text(current_words),
            words=tuple(current_words),
        )
    )
    return tuple(turns)


def apply_speaker_names(
    turns: Sequence[SpeakerTurn],
    *,
    speaker_names: Sequence[str] = (),
    speaker_map: Sequence[tuple[str, str]] = (),
) -> tuple[tuple[SpeakerTurn, ...], tuple[tuple[str, str], ...]]:
    """Remap speaker IDs using positional names and/or explicit key-value mappings.

    Positional ``speaker_names`` are assigned first in order of first appearance;
    explicit ``speaker_map`` pairs are applied second and may target either the
    original cluster ID or a label already assigned by ``speaker_names``.

    Args:
        turns: Ordered speaker turns to relabel.
        speaker_names: Positional display names matching first-seen speaker order.
        speaker_map: Explicit ``(source_label, target_name)`` rename pairs.

    Returns:
        Two-tuple of ``(remapped_turns, mapping_pairs)`` where ``mapping_pairs``
        records ``(original_speaker_id, resolved_name)`` in first-seen order.
    """
    ordered_ids: list[str] = []
    seen: set[str] = set()
    for turn in turns:
        if turn.speaker not in seen:
            seen.add(turn.speaker)
            ordered_ids.append(turn.speaker)

    resolved: dict[str, str] = {speaker_id: speaker_id for speaker_id in ordered_ids}
    for idx, name in enumerate(speaker_names):
        cleaned = name.strip()
        if cleaned and idx < len(ordered_ids):
            resolved[ordered_ids[idx]] = cleaned

    explicit = {k.strip(): v.strip() for k, v in speaker_map if k.strip() and v.strip()}
    # Apply explicit --map entries after positional --names so users can either
    # target raw SPEAKER_00 IDs or refine an already-labeled transcript.
    for source_id, current_name in list(resolved.items()):
        if source_id in explicit:
            resolved[source_id] = explicit[source_id]
        elif current_name in explicit:
            resolved[source_id] = explicit[current_name]

    remapped_turns = tuple(
        SpeakerTurn(
            speaker=resolved.get(turn.speaker, turn.speaker),
            start=turn.start,
            end=turn.end,
            text=turn.text,
            words=turn.words,
        )
        for turn in turns
    )
    mapping_pairs = tuple((k, resolved[k]) for k in ordered_ids)
    return remapped_turns, mapping_pairs


def summarize_speakers(
    turns: Sequence[SpeakerTurn],
    *,
    max_quotes: int = 3,
    max_quote_chars: int = 120,
) -> tuple[SpeakerSummary, ...]:
    """Compute per-speaker speaking totals and representative identification quotes.

    Prefers substantive turns (at least 25 characters) when selecting preview
    quotes so filler interjections such as ``"Yeah."`` do not obscure who is
    speaking, falling back to all turns if a speaker only has brief utterances.

    Args:
        turns: Ordered conversational speaker turns.
        max_quotes: Maximum number of sample quotes retained per speaker.
        max_quote_chars: Maximum character length per quote before ellipsis
            truncation.

    Returns:
        Tuple of ``SpeakerSummary`` entries ordered by first appearance.
    """
    order: list[str] = []
    grouped: dict[str, list[SpeakerTurn]] = {}
    for turn in turns:
        if turn.speaker not in grouped:
            order.append(turn.speaker)
            grouped[turn.speaker] = []
        grouped[turn.speaker].append(turn)

    summaries: list[SpeakerSummary] = []
    for speaker in order:
        speaker_turns = grouped[speaker]
        total_seconds = sum(max(0.0, t.end - t.start) for t in speaker_turns)
        # Prefer substantive turns (>= 25 chars) so quotes identify each voice
        # rather than printing short backchannels like "uh-huh" or "yeah".
        substantive = [t for t in speaker_turns if len(t.text) >= 25]
        quote_source = substantive if substantive else speaker_turns
        quotes: list[tuple[float, str]] = []
        for turn in quote_source[:max_quotes]:
            snippet = turn.text
            if len(snippet) > max_quote_chars:
                snippet = snippet[: max_quote_chars - 1].rstrip() + "…"
            quotes.append((turn.start, snippet))
        summaries.append(
            SpeakerSummary(
                speaker=speaker,
                turn_count=len(speaker_turns),
                total_seconds=total_seconds,
                sample_quotes=tuple(quotes),
            )
        )
    return tuple(summaries)
