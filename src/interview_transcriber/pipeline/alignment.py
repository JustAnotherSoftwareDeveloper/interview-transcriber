"""Pure word-to-speaker alignment, turn merging, and speaker summaries."""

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

_ATTACH_LEFT_PUNCT = re.compile(r"^[,.;:!?\)\]\}%']|^(?:n't|'s|'re|'ve|'ll|'d|'m)\b")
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

    best_overlap = 0.0
    best_speaker: str | None = None
    for span in spans:
        ov = _overlap(start, end, span.start, span.end)
        if ov > best_overlap:
            best_overlap = ov
            best_speaker = span.speaker_id

    if best_speaker is not None:
        return best_speaker

    midpoint = (start + end) / 2.0
    nearest = min(spans, key=lambda s: _distance_to_span(midpoint, s))
    return nearest.speaker_id


def assign_speakers_to_words(
    segments: Sequence[RawSegment],
    spans: Sequence[SpeakerSpan],
) -> tuple[LabeledWord, ...]:
    """Assign every recognized word to the best matching diarization speaker span."""
    labeled: list[LabeledWord] = []
    for segment in segments:
        if segment.words:
            for word in segment.words:
                if not word.text.strip():
                    continue
                speaker = _pick_speaker(word.start, word.end, spans)
                labeled.append(LabeledWord(speaker=speaker, word=word))
        elif segment.text.strip():
            synthetic = Word(
                text=segment.text.strip(),
                start=segment.start,
                end=segment.end,
            )
            speaker = _pick_speaker(segment.start, segment.end, spans)
            labeled.append(LabeledWord(speaker=speaker, word=synthetic))
    return tuple(labeled)


def join_words_text(words: Sequence[Word]) -> str:
    """Join word tokens into clean prose without stray spaces before punctuation."""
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
    """Merge consecutive words from the same speaker into readable dialogue turns."""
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
    """Remap speaker IDs using ordered names and/or explicit key-value mappings."""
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
    """Compute per-speaker speaking totals and representative quotes."""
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
