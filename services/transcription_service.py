from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from faster_whisper import WhisperModel

import config
from services.audio_service import AudioProcessingError, AudioPreprocessResult, preprocess_audio
from utils.file_utils import ensure_project_dirs
from utils.timestamps import format_timestamp_range


ProgressCallback = Callable[[str], None]


class TranscriptionError(RuntimeError):
    pass


@dataclass(frozen=True)
class TranscriptionSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    source_path: Path
    preprocessed_audio_path: Path
    clean_transcript_path: Path
    timestamp_transcript_path: Path
    segments: list[TranscriptionSegment]
    language: str | None
    language_probability: float | None
    duration_seconds: float


def language_from_mode(mode: str | None) -> str | None:
    if mode is None:
        return config.WHISPER_LANGUAGE

    normalized = mode.strip().lower()
    if normalized in {"auto", "none"}:
        return None
    if normalized in {"ur", "urdu", "urdu-dominant", "urdu_dominant"}:
        return "ur"
    if normalized in {"en", "english", "english-dominant", "english_dominant"}:
        return "en"

    raise TranscriptionError("Language must be one of: auto, ur, en.")


def load_whisper_model(model_name: str, local_files_only: bool = False) -> WhisperModel:
    try:
        return WhisperModel(
            model_name,
            device=config.WHISPER_DEVICE,
            compute_type=config.WHISPER_COMPUTE_TYPE,
            cpu_threads=config.WHISPER_CPU_THREADS,
            num_workers=config.WHISPER_NUM_WORKERS,
            download_root=str(config.WHISPER_MODELS_DIR),
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise TranscriptionError(
            "Could not load faster-whisper model. Check model name, local model files, "
            "internet access for first download, and Microsoft Visual C++ Redistributable."
        ) from exc


def transcribe_audio(
    audio_path: Path,
    model_name: str | None = None,
    language_mode: str | None = None,
    local_files_only: bool = False,
    progress: ProgressCallback | None = None,
) -> TranscriptionResult:
    ensure_project_dirs()
    progress = progress or (lambda message: None)

    try:
        progress("Audio preprocessing...")
        preprocessed = preprocess_audio(audio_path)
    except AudioProcessingError as exc:
        raise TranscriptionError(str(exc)) from exc

    return transcribe_preprocessed_audio(
        preprocessed,
        model_name=model_name,
        language_mode=language_mode,
        local_files_only=local_files_only,
        progress=progress,
    )


def transcribe_preprocessed_audio(
    preprocessed: AudioPreprocessResult,
    model_name: str | None = None,
    language_mode: str | None = None,
    local_files_only: bool = False,
    progress: ProgressCallback | None = None,
    task: str | None = None,
    clean_filename: str = "clean_transcription.txt",
    timestamp_filename: str = "timestamp_transcription.txt",
) -> TranscriptionResult:
    ensure_project_dirs()
    progress = progress or (lambda message: None)
    model_name = model_name or config.WHISPER_MODEL
    language = language_from_mode(language_mode)

    progress(f"Loading faster-whisper model: {model_name}")
    model = load_whisper_model(model_name, local_files_only=local_files_only)

    task_name = task or config.WHISPER_TASK
    if task_name not in {"transcribe", "translate"}:
        raise TranscriptionError("Whisper task must be 'transcribe' or 'translate'.")

    progress("Translating audio to English..." if task_name == "translate" else "Transcribing...")
    try:
        raw_segments, info = model.transcribe(
            str(preprocessed.output_path),
            language=language,
            task=task_name,
            beam_size=config.WHISPER_BEAM_SIZE,
            temperature=config.WHISPER_TEMPERATURE,
            condition_on_previous_text=config.WHISPER_CONDITION_ON_PREVIOUS_TEXT,
            repetition_penalty=config.WHISPER_REPETITION_PENALTY,
            no_repeat_ngram_size=config.WHISPER_NO_REPEAT_NGRAM_SIZE,
            no_speech_threshold=config.WHISPER_NO_SPEECH_THRESHOLD,
            vad_filter=config.WHISPER_VAD_FILTER,
            vad_parameters=config.WHISPER_VAD_PARAMETERS,
            word_timestamps=False,
        )

        segments: list[TranscriptionSegment] = []
        for index, segment in enumerate(raw_segments, start=1):
            text = segment.text.strip()
            if not text:
                continue
            progress(f"Segment {index}: {format_timestamp_range(segment.start, segment.end)}")
            segments.append(
                TranscriptionSegment(
                    start=float(segment.start),
                    end=float(segment.end),
                    text=text,
                )
            )
    except Exception as exc:
        raise TranscriptionError("Transcription failed while processing audio.") from exc

    if not segments:
        raise TranscriptionError("No speech was detected in the audio.")

    clean_path, timestamp_path = write_transcription_files(
        segments,
        clean_filename=clean_filename,
        timestamp_filename=timestamp_filename,
    )
    progress("TXT exports written.")

    return TranscriptionResult(
        source_path=preprocessed.source_path,
        preprocessed_audio_path=preprocessed.output_path,
        clean_transcript_path=clean_path,
        timestamp_transcript_path=timestamp_path,
        segments=segments,
        language=getattr(info, "language", language),
        language_probability=getattr(info, "language_probability", None),
        duration_seconds=preprocessed.processed_duration_seconds,
    )


def translate_preprocessed_audio_to_english(
    preprocessed: AudioPreprocessResult,
    model_name: str | None = None,
    language_mode: str | None = None,
    local_files_only: bool = False,
    progress: ProgressCallback | None = None,
) -> TranscriptionResult:
    return transcribe_preprocessed_audio(
        preprocessed,
        model_name=model_name,
        language_mode=language_mode,
        local_files_only=local_files_only,
        progress=progress,
        task="translate",
        clean_filename="english_translation_raw.txt",
        timestamp_filename="english_timestamp_translation.txt",
    )


def write_transcription_files(
    segments: list[TranscriptionSegment],
    output_dir: Path | None = None,
    clean_filename: str = "clean_transcription.txt",
    timestamp_filename: str = "timestamp_transcription.txt",
) -> tuple[Path, Path]:
    output_dir = Path(output_dir or config.OUTPUTS_DIR).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    clean_path = output_dir / clean_filename
    timestamp_path = output_dir / timestamp_filename

    clean_text = "\n".join(segment.text for segment in segments).strip() + "\n"
    timestamp_blocks = [
        f"{format_timestamp_range(segment.start, segment.end)}\n{segment.text}"
        for segment in segments
    ]

    clean_path.write_text(clean_text, encoding="utf-8")
    timestamp_path.write_text("\n\n".join(timestamp_blocks).strip() + "\n", encoding="utf-8")

    return clean_path, timestamp_path
