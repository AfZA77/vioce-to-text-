from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

import config
from utils.file_utils import ensure_project_dirs, validate_audio_file


class AudioProcessingError(RuntimeError):
    pass


@dataclass(frozen=True)
class AudioPreprocessResult:
    source_path: Path
    output_path: Path
    audio: np.ndarray
    original_sample_rate: int
    target_sample_rate: int
    original_channels: int
    original_duration_seconds: float
    processed_duration_seconds: float


def _read_audio(path: Path) -> tuple[np.ndarray, int]:
    try:
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
        return np.asarray(audio, dtype=np.float32), int(sample_rate)
    except Exception:
        try:
            audio, sample_rate = librosa.load(path, sr=None, mono=False, dtype=np.float32)
            return np.asarray(audio, dtype=np.float32), int(sample_rate)
        except Exception as exc:
            raise AudioProcessingError(
                "Could not decode audio. For MP3/M4A, install FFmpeg if decoding fails."
            ) from exc


def _normalize_shape(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio

    if audio.ndim != 2:
        raise AudioProcessingError(f"Unsupported audio shape: {audio.shape}")

    # librosa returns channel-first arrays for multi-channel audio.
    if audio.shape[0] <= 8 and audio.shape[1] > audio.shape[0]:
        return audio.T

    return audio


def _to_mono(audio: np.ndarray) -> tuple[np.ndarray, int]:
    audio = _normalize_shape(audio)

    if audio.ndim == 1:
        return audio.astype(np.float32, copy=False), 1

    channels = int(audio.shape[1])
    mono = audio.mean(axis=1)
    return mono.astype(np.float32, copy=False), channels


def _resample(audio: np.ndarray, original_sample_rate: int, target_sample_rate: int) -> np.ndarray:
    if original_sample_rate == target_sample_rate:
        return audio.astype(np.float32, copy=False)

    resampled = librosa.resample(
        y=audio,
        orig_sr=original_sample_rate,
        target_sr=target_sample_rate,
        res_type="soxr_hq",
    )
    return np.asarray(resampled, dtype=np.float32)


def preprocess_audio(audio_path: Path, output_path: Path | None = None) -> AudioPreprocessResult:
    ensure_project_dirs()
    try:
        source_path = validate_audio_file(audio_path)
    except (FileNotFoundError, ValueError) as exc:
        raise AudioProcessingError(str(exc)) from exc

    audio, original_sample_rate = _read_audio(source_path)
    mono_audio, original_channels = _to_mono(audio)

    if mono_audio.size == 0:
        raise AudioProcessingError("Audio file contains no samples.")

    processed_audio = _resample(
        mono_audio,
        original_sample_rate=original_sample_rate,
        target_sample_rate=config.TARGET_SAMPLE_RATE,
    )
    processed_audio = np.ascontiguousarray(processed_audio, dtype=np.float32)

    if output_path is None:
        output_path = config.TEMP_DIR / f"{source_path.stem}_mono_16k.wav"
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sf.write(output_path, processed_audio, config.TARGET_SAMPLE_RATE, subtype="PCM_16")

    return AudioPreprocessResult(
        source_path=source_path,
        output_path=output_path,
        audio=processed_audio,
        original_sample_rate=original_sample_rate,
        target_sample_rate=config.TARGET_SAMPLE_RATE,
        original_channels=original_channels,
        original_duration_seconds=float(mono_audio.size / original_sample_rate),
        processed_duration_seconds=float(processed_audio.size / config.TARGET_SAMPLE_RATE),
    )
