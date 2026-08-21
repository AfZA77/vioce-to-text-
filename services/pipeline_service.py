from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

import config
from services.audio_service import AudioProcessingError, preprocess_audio
from services.diarization_service import DiarizationError, DiarizationResult, diarize_preprocessed_audio
from services.transcript_merge_service import (
    SpeakerTranscriptResult,
    TranscriptMergeError,
    merge_transcript_with_speakers,
)
from services.transcription_service import (
    TranscriptionError,
    TranscriptionResult,
    transcribe_preprocessed_audio,
)
from utils.file_utils import cleanup_temp_file, ensure_project_dirs


ProgressCallback = Callable[[str], None]


class PipelineError(RuntimeError):
    pass


@dataclass(frozen=True)
class FullPipelineResult:
    transcription: TranscriptionResult
    diarization: DiarizationResult
    speaker_transcript: SpeakerTranscriptResult
    elapsed_seconds: float
    deleted_temp_files: list[Path]


def run_full_pipeline(
    audio_path: Path,
    model_name: str | None = None,
    language_mode: str | None = None,
    local_files_only: bool = False,
    speaker_count: str | int | None = None,
    cluster_threshold: float | None = None,
    progress: ProgressCallback | None = None,
) -> FullPipelineResult:
    ensure_project_dirs()
    progress = progress or (lambda message: None)
    started = perf_counter()
    deleted_temp_files: list[Path] = []

    try:
        progress("Audio preprocessing...")
        preprocessed = preprocess_audio(audio_path)
        progress(f"Audio duration: {preprocessed.processed_duration_seconds:.1f} seconds")

        transcription = transcribe_preprocessed_audio(
            preprocessed,
            model_name=model_name,
            language_mode=language_mode,
            local_files_only=local_files_only,
            progress=progress,
        )

        diarization = diarize_preprocessed_audio(
            preprocessed,
            speaker_count=speaker_count,
            cluster_threshold=cluster_threshold,
            progress=progress,
        )

        progress("Merging transcript with speaker timeline...")
        speaker_transcript = merge_transcript_with_speakers(transcription, diarization)

        if config.DELETE_TEMP_FILES and cleanup_temp_file(preprocessed.output_path):
            deleted_temp_files.append(preprocessed.output_path)
            progress(f"Temporary file deleted: {preprocessed.output_path.name}")

    except (AudioProcessingError, TranscriptionError, DiarizationError, TranscriptMergeError) as exc:
        raise PipelineError(str(exc)) from exc

    return FullPipelineResult(
        transcription=transcription,
        diarization=diarization,
        speaker_transcript=speaker_transcript,
        elapsed_seconds=perf_counter() - started,
        deleted_temp_files=deleted_temp_files,
    )
