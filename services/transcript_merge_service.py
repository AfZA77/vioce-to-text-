from dataclasses import dataclass
from pathlib import Path

import config
from services.diarization_service import DiarizationResult, SpeakerSegment
from services.transcription_service import TranscriptionResult, TranscriptionSegment
from utils.timestamps import format_timestamp_range


class TranscriptMergeError(RuntimeError):
    pass


@dataclass(frozen=True)
class SpeakerTranscriptSegment:
    start: float
    end: float
    speaker: str
    text: str
    overlap_seconds: float
    uncertain: bool = False


@dataclass(frozen=True)
class SpeakerTranscriptResult:
    speaker_transcript_path: Path
    segments: list[SpeakerTranscriptSegment]


def temporal_overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def speaker_for_transcript_segment(
    transcript_segment: TranscriptionSegment,
    speaker_segments: list[SpeakerSegment],
) -> tuple[str, float, bool]:
    overlaps = [
        (
            temporal_overlap(
                transcript_segment.start,
                transcript_segment.end,
                speaker_segment.start,
                speaker_segment.end,
            ),
            speaker_segment.speaker,
        )
        for speaker_segment in speaker_segments
    ]
    overlaps = [(overlap, speaker) for overlap, speaker in overlaps if overlap > 0]

    if overlaps:
        overlaps.sort(key=lambda item: item[0], reverse=True)
        best_overlap, best_speaker = overlaps[0]
        uncertain = len(overlaps) > 1 and overlaps[1][0] >= best_overlap * 0.80
        return best_speaker, best_overlap, uncertain

    midpoint = (transcript_segment.start + transcript_segment.end) / 2
    containing = [
        speaker_segment
        for speaker_segment in speaker_segments
        if speaker_segment.start <= midpoint <= speaker_segment.end
    ]
    if containing:
        return containing[0].speaker, 0.0, True

    nearest = min(
        speaker_segments,
        key=lambda speaker_segment: min(
            abs(midpoint - speaker_segment.start),
            abs(midpoint - speaker_segment.end),
        ),
        default=None,
    )
    if nearest is None:
        return "Unknown Speaker", 0.0, True
    return nearest.speaker, 0.0, True


def merge_consecutive_segments(
    segments: list[SpeakerTranscriptSegment],
    max_gap_seconds: float = 1.0,
) -> list[SpeakerTranscriptSegment]:
    if not segments:
        return []

    merged: list[SpeakerTranscriptSegment] = []
    current = segments[0]

    for segment in segments[1:]:
        gap = segment.start - current.end
        if (
            segment.speaker == current.speaker
            and not current.uncertain
            and not segment.uncertain
            and gap <= max_gap_seconds
        ):
            current = SpeakerTranscriptSegment(
                start=current.start,
                end=segment.end,
                speaker=current.speaker,
                text=f"{current.text} {segment.text}".strip(),
                overlap_seconds=current.overlap_seconds + segment.overlap_seconds,
                uncertain=False,
            )
        else:
            merged.append(current)
            current = segment

    merged.append(current)
    return merged


def merge_transcript_with_speakers(
    transcription: TranscriptionResult,
    diarization: DiarizationResult,
    output_dir: Path | None = None,
    merge_same_speaker: bool = True,
) -> SpeakerTranscriptResult:
    if not transcription.segments:
        raise TranscriptMergeError("Cannot merge because transcript has no segments.")

    if not diarization.segments:
        raise TranscriptMergeError("Cannot merge because speaker timeline has no segments.")

    assigned = []
    for segment in transcription.segments:
        speaker, overlap_seconds, uncertain = speaker_for_transcript_segment(
            segment,
            diarization.segments,
        )
        assigned.append(
            SpeakerTranscriptSegment(
                start=segment.start,
                end=segment.end,
                speaker=speaker,
                text=segment.text,
                overlap_seconds=overlap_seconds,
                uncertain=uncertain,
            )
        )

    if merge_same_speaker:
        assigned = merge_consecutive_segments(assigned)

    path = write_speaker_transcript(assigned, output_dir=output_dir)
    return SpeakerTranscriptResult(speaker_transcript_path=path, segments=assigned)


def write_speaker_transcript(
    segments: list[SpeakerTranscriptSegment],
    output_dir: Path | None = None,
    filename: str = "speaker_transcription.txt",
) -> Path:
    output_dir = Path(output_dir or config.OUTPUTS_DIR).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    blocks = []
    for segment in segments:
        overlap_note = "\n[Overlap uncertain]" if segment.uncertain else ""
        blocks.append(
            f"{format_timestamp_range(segment.start, segment.end)} {segment.speaker}:"
            f"{overlap_note}\n{segment.text}"
        )

    output_path.write_text("\n\n".join(blocks).strip() + "\n", encoding="utf-8")
    return output_path
