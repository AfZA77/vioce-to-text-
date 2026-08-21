from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import sherpa_onnx

import config
from services.audio_service import AudioProcessingError, AudioPreprocessResult, preprocess_audio
from utils.file_utils import ensure_project_dirs
from utils.timestamps import format_timestamp_range


ProgressCallback = Callable[[str], None]


class DiarizationError(RuntimeError):
    pass


@dataclass(frozen=True)
class SpeakerSegment:
    start: float
    end: float
    speaker: str
    raw_speaker: int


@dataclass(frozen=True)
class DiarizationResult:
    source_path: Path
    preprocessed_audio_path: Path
    speaker_timeline_path: Path
    segments: list[SpeakerSegment]
    num_speakers: int
    speaker_mapping: dict[int, str]
    num_clusters: int
    cluster_threshold: float


def parse_speaker_count(value: str | int | None) -> int:
    if value is None:
        return -1

    if isinstance(value, int):
        return value if value > 0 else -1

    normalized = value.strip().lower()
    if normalized == "auto":
        return -1

    try:
        count = int(normalized)
    except ValueError as exc:
        raise DiarizationError("Speaker count must be 'auto' or a positive integer.") from exc

    if count <= 0:
        raise DiarizationError("Speaker count must be 'auto' or a positive integer.")

    return count


def validate_diarization_models() -> tuple[Path, Path]:
    segmentation_model = config.PYANNOTE_SEGMENTATION_DIR / "model.onnx"
    embedding_model = config.WESPEAKER_MODEL_PATH

    missing = []
    if not segmentation_model.is_file():
        missing.append(str(segmentation_model))
    if not embedding_model.is_file():
        missing.append(str(embedding_model))

    if missing:
        raise DiarizationError(
            "Speaker diarization model file(s) missing:\n"
            + "\n".join(missing)
            + "\nRun the Phase 4 model download commands first."
        )

    return segmentation_model, embedding_model


def build_diarizer(num_clusters: int, cluster_threshold: float):
    segmentation_model, embedding_model = validate_diarization_models()

    segmentation = sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
            model=str(segmentation_model)
        ),
        num_threads=config.SPEAKER_NUM_THREADS,
        provider=config.SPEAKER_PROVIDER,
    )
    embedding = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(embedding_model),
        num_threads=config.SPEAKER_NUM_THREADS,
        provider=config.SPEAKER_PROVIDER,
    )
    clustering = sherpa_onnx.FastClusteringConfig(
        num_clusters=num_clusters,
        threshold=cluster_threshold,
    )
    diarization_config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=segmentation,
        embedding=embedding,
        clustering=clustering,
        min_duration_on=config.SPEAKER_MIN_DURATION_ON,
        min_duration_off=config.SPEAKER_MIN_DURATION_OFF,
    )

    if not diarization_config.validate():
        raise DiarizationError("sherpa-onnx rejected the diarization configuration.")

    try:
        return sherpa_onnx.OfflineSpeakerDiarization(diarization_config)
    except Exception as exc:
        raise DiarizationError("Could not initialize sherpa-onnx speaker diarization.") from exc


def diarize_audio(
    audio_path: Path,
    speaker_count: str | int | None = None,
    cluster_threshold: float | None = None,
    progress: ProgressCallback | None = None,
) -> DiarizationResult:
    ensure_project_dirs()
    progress = progress or (lambda message: None)

    try:
        progress("Audio preprocessing...")
        preprocessed = preprocess_audio(audio_path)
    except AudioProcessingError as exc:
        raise DiarizationError(str(exc)) from exc

    return diarize_preprocessed_audio(
        preprocessed,
        speaker_count=speaker_count,
        cluster_threshold=cluster_threshold,
        progress=progress,
    )


def diarize_preprocessed_audio(
    preprocessed: AudioPreprocessResult,
    speaker_count: str | int | None = None,
    cluster_threshold: float | None = None,
    progress: ProgressCallback | None = None,
) -> DiarizationResult:
    ensure_project_dirs()
    progress = progress or (lambda message: None)
    num_clusters = parse_speaker_count(speaker_count if speaker_count is not None else config.SPEAKER_MODE)
    threshold = float(cluster_threshold if cluster_threshold is not None else config.SPEAKER_CLUSTER_THRESHOLD)

    if not 0.0 < threshold <= 1.0:
        raise DiarizationError("Speaker cluster threshold must be between 0.0 and 1.0.")

    progress("Loading sherpa-onnx speaker diarization models...")
    diarizer = build_diarizer(num_clusters=num_clusters, cluster_threshold=threshold)

    if preprocessed.target_sample_rate != diarizer.sample_rate:
        raise DiarizationError(
            f"Diarization sample-rate mismatch: audio is {preprocessed.target_sample_rate} Hz, "
            f"model expects {diarizer.sample_rate} Hz."
        )

    last_percent = -1

    def callback(done: int, total: int) -> int:
        nonlocal last_percent
        if total <= 0:
            return 0
        percent = int(done * 100 / total)
        if percent != last_percent and percent % 10 == 0:
            progress(f"Speaker detection: {percent}%")
            last_percent = percent
        return 0

    progress("Detecting speakers...")
    try:
        raw_result = diarizer.process(preprocessed.audio, callback=callback)
        raw_segments = list(raw_result.sort_by_start_time())
    except Exception as exc:
        raise DiarizationError("Speaker diarization failed while processing audio.") from exc

    if not raw_segments:
        raise DiarizationError("No speaker segments were detected.")

    mapping: dict[int, str] = {}
    segments: list[SpeakerSegment] = []
    for raw in raw_segments:
        raw_speaker = int(raw.speaker)
        if raw_speaker not in mapping:
            mapping[raw_speaker] = f"Person {len(mapping) + 1}"
        segments.append(
            SpeakerSegment(
                start=float(raw.start),
                end=float(raw.end),
                speaker=mapping[raw_speaker],
                raw_speaker=raw_speaker,
            )
        )

    timeline_path = write_speaker_timeline(segments)
    progress("Speaker timeline written.")

    return DiarizationResult(
        source_path=preprocessed.source_path,
        preprocessed_audio_path=preprocessed.output_path,
        speaker_timeline_path=timeline_path,
        segments=segments,
        num_speakers=len(mapping),
        speaker_mapping=mapping,
        num_clusters=num_clusters,
        cluster_threshold=threshold,
    )


def write_speaker_timeline(
    segments: list[SpeakerSegment],
    output_dir: Path | None = None,
) -> Path:
    output_dir = Path(output_dir or config.OUTPUTS_DIR).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = output_dir / "speaker_timeline.txt"

    lines = [
        f"{format_timestamp_range(segment.start, segment.end)} {segment.speaker}"
        for segment in segments
    ]
    timeline_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return timeline_path
