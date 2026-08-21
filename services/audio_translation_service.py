import re
from pathlib import Path
from typing import Callable

import config
from services.audio_service import AudioProcessingError, preprocess_audio
from services.diarization_service import SpeakerSegment
from services.transcript_merge_service import (
    SpeakerTranscriptSegment,
    merge_consecutive_segments,
    speaker_for_transcript_segment,
    write_speaker_transcript,
)
from services.transcription_service import (
    TranscriptionError,
    translate_preprocessed_audio_to_english,
)
from utils.file_utils import cleanup_temp_file, ensure_project_dirs


ProgressCallback = Callable[[str], None]


class AudioTranslationError(RuntimeError):
    pass


TIMELINE_RE = re.compile(
    r"^\[(?P<start>\d{2}:\d{2}:\d{2})\s+-\s+(?P<end>\d{2}:\d{2}:\d{2})\]\s+(?P<speaker>.+?)\s*$"
)


def _timestamp_to_seconds(value: str) -> float:
    hours, minutes, seconds = (int(part) for part in value.split(":"))
    return float(hours * 3600 + minutes * 60 + seconds)


def parse_speaker_timeline(path: Path) -> list[SpeakerSegment]:
    path = Path(path).resolve()
    if not path.is_file():
        raise AudioTranslationError(f"Speaker timeline not found: {path}")

    raw_to_id: dict[str, int] = {}
    segments: list[SpeakerSegment] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        match = TIMELINE_RE.match(line)
        if not match:
            continue
        speaker = match.group("speaker")
        if speaker not in raw_to_id:
            raw_to_id[speaker] = len(raw_to_id)
        segments.append(
            SpeakerSegment(
                start=_timestamp_to_seconds(match.group("start")),
                end=_timestamp_to_seconds(match.group("end")),
                speaker=speaker,
                raw_speaker=raw_to_id[speaker],
            )
        )

    if not segments:
        raise AudioTranslationError("Speaker timeline does not contain usable segments.")
    return segments


def translate_audio_to_speaker_english(
    audio_path: Path,
    speaker_timeline_path: Path,
    model_name: str | None = None,
    language_mode: str | None = None,
    local_files_only: bool = True,
    output_dir: Path | None = None,
    progress: ProgressCallback | None = None,
) -> Path:
    ensure_project_dirs()
    progress = progress or (lambda message: None)
    output_dir = Path(output_dir or config.OUTPUTS_DIR).resolve()

    try:
        progress("Preparing audio for English translation...")
        preprocessed = preprocess_audio(audio_path)
        progress("Running Whisper speech translation...")
        translation = translate_preprocessed_audio_to_english(
            preprocessed,
            model_name=model_name,
            language_mode=language_mode,
            local_files_only=local_files_only,
            progress=progress,
        )
        speaker_segments = parse_speaker_timeline(speaker_timeline_path)

        assigned = []
        for segment in translation.segments:
            speaker, overlap_seconds, uncertain = speaker_for_transcript_segment(
                segment,
                speaker_segments,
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

        assigned = merge_consecutive_segments(assigned)
        output_path = write_speaker_transcript(
            assigned,
            output_dir=output_dir,
            filename="english_translation.txt",
        )

        if config.DELETE_TEMP_FILES:
            cleanup_temp_file(preprocessed.output_path)

        return output_path
    except (AudioProcessingError, TranscriptionError, AudioTranslationError) as exc:
        raise AudioTranslationError(str(exc)) from exc
    except Exception as exc:
        raise AudioTranslationError("Whisper audio translation failed.") from exc
