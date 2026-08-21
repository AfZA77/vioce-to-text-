import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import config
from services.audio_service import AudioProcessingError, preprocess_audio
from services.diarization_service import DiarizationError, diarize_audio
from services.pipeline_service import PipelineError, run_full_pipeline
from services.transcript_merge_service import TranscriptMergeError
from services.transcription_service import TranscriptionError, transcribe_audio
from utils.file_utils import ensure_project_dirs
from utils.timestamps import format_duration


def configure_logging() -> None:
    ensure_project_dirs()
    log_path = config.LOGS_DIR / "app.log"
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )


def create_self_test_audio() -> Path:
    ensure_project_dirs()
    sample_rate = 44100
    duration_seconds = 2.0
    t = np.linspace(0.0, duration_seconds, int(sample_rate * duration_seconds), endpoint=False)

    left = 0.20 * np.sin(2 * np.pi * 440 * t)
    right = 0.10 * np.sin(2 * np.pi * 660 * t)
    stereo = np.column_stack([left, right]).astype(np.float32)

    path = config.TEMP_DIR / "phase2_stereo_self_test.wav"
    sf.write(path, stereo, sample_rate, subtype="PCM_16")
    return path


def print_report(result) -> None:
    print()
    print("Audio preprocessing report")
    print(f"Input file: {result.source_path}")
    print(f"Original sample rate: {result.original_sample_rate} Hz")
    print(f"Original channels: {result.original_channels}")
    print(f"Original duration: {format_duration(result.original_duration_seconds)}")
    print(f"Processed file: {result.output_path}")
    print(f"Processed sample rate: {result.target_sample_rate} Hz")
    print("Processed channels: 1")
    print(f"Processed dtype: {result.audio.dtype}")
    print(f"Processed duration: {format_duration(result.processed_duration_seconds)}")
    print("Status: OK")


def print_transcription_report(result) -> None:
    print()
    print("Transcription report")
    print(f"Input file: {result.source_path}")
    print(f"Preprocessed file: {result.preprocessed_audio_path}")
    print(f"Detected language: {result.language or 'auto'}")
    if result.language_probability is not None:
        print(f"Language probability: {result.language_probability:.2f}")
    print(f"Audio duration: {format_duration(result.duration_seconds)}")
    print(f"Segments: {len(result.segments)}")
    print(f"Clean TXT: {result.clean_transcript_path}")
    print(f"Timestamp TXT: {result.timestamp_transcript_path}")
    print("Status: OK")


def print_diarization_report(result) -> None:
    print()
    print("Speaker diarization report")
    print(f"Input file: {result.source_path}")
    print(f"Preprocessed file: {result.preprocessed_audio_path}")
    print(f"Speaker mode: {'auto' if result.num_clusters == -1 else result.num_clusters}")
    print(f"Cluster threshold: {result.cluster_threshold:.2f}")
    print(f"Detected speakers: {result.num_speakers}")
    print(f"Speaker segments: {len(result.segments)}")
    print(f"Speaker timeline: {result.speaker_timeline_path}")
    print("Status: OK")


def print_full_pipeline_report(result) -> None:
    transcription = result.transcription
    diarization = result.diarization
    speaker_transcript = result.speaker_transcript

    print()
    print("Full pipeline report")
    print(f"Input file: {transcription.source_path}")
    print(f"Detected language: {transcription.language or 'auto'}")
    print(f"Transcript segments: {len(transcription.segments)}")
    print(f"Detected speakers: {diarization.num_speakers}")
    print(f"Speaker transcript segments: {len(speaker_transcript.segments)}")
    print(f"Clean TXT: {transcription.clean_transcript_path}")
    print(f"Timestamp TXT: {transcription.timestamp_transcript_path}")
    print(f"Speaker timeline: {diarization.speaker_timeline_path}")
    print(f"Speaker transcript: {speaker_transcript.speaker_transcript_path}")
    print(f"Temporary files deleted: {len(result.deleted_temp_files)}")
    print(f"Total processing time: {format_duration(result.elapsed_seconds)}")
    print("Status: OK")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local audio preprocessing and faster-whisper transcription."
    )
    parser.add_argument(
        "--audio",
        type=Path,
        help="Path to a WAV/MP3/M4A/FLAC/OGG file.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Generate a small stereo WAV and verify preprocessing without user audio.",
    )
    parser.add_argument(
        "--transcribe",
        action="store_true",
        help="Run Phase 3 faster-whisper transcription and TXT export.",
    )
    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Run Phase 4 sherpa-onnx speaker diarization and timeline export.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run transcription, diarization, timestamp merge, and all TXT exports.",
    )
    parser.add_argument(
        "--model",
        choices=["small", "medium"],
        default=config.WHISPER_MODEL,
        help="Whisper model size to use for transcription.",
    )
    parser.add_argument(
        "--language",
        choices=["auto", "ur", "en"],
        default=config.WHISPER_LANGUAGE,
        help="Language mode: auto, ur for Urdu dominant, en for English dominant.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load faster-whisper only from local model files. Use after first model download.",
    )
    parser.add_argument(
        "--speakers",
        default="auto",
        help="Speaker count for diarization: auto or a positive integer such as 2, 3, 4.",
    )
    parser.add_argument(
        "--speaker-threshold",
        type=float,
        default=config.SPEAKER_CLUSTER_THRESHOLD,
        help="Auto-clustering threshold for diarization. Larger values usually produce fewer speakers.",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()

    if args.self_test:
        audio_path = create_self_test_audio()
    elif args.audio:
        audio_path = args.audio
    else:
        print("Provide --audio <path> or use --self-test.")
        return 2

    try:
        full_pipeline = args.full or (args.transcribe and args.diarize)

        if full_pipeline:
            print("Starting full transcription + diarization pipeline...")
            result = run_full_pipeline(
                audio_path,
                model_name=args.model,
                language_mode=args.language,
                local_files_only=args.offline,
                speaker_count=args.speakers,
                cluster_threshold=args.speaker_threshold,
                progress=print,
            )
            print("Full pipeline completed.")
            print_full_pipeline_report(result)
        elif args.transcribe:
            print("Starting transcription...")
            result = transcribe_audio(
                audio_path,
                model_name=args.model,
                language_mode=args.language,
                local_files_only=args.offline,
                progress=print,
            )
            print("Transcription completed.")
            print_transcription_report(result)
        elif args.diarize:
            print("Starting speaker diarization...")
            result = diarize_audio(
                audio_path,
                speaker_count=args.speakers,
                cluster_threshold=args.speaker_threshold,
                progress=print,
            )
            print("Speaker diarization completed.")
            print_diarization_report(result)
        else:
            print("Loading audio...")
            result = preprocess_audio(audio_path)
            print("Preprocessing completed.")
            print_report(result)
        return 0
    except AudioProcessingError as exc:
        logging.exception("Audio preprocessing failed")
        print(f"Audio preprocessing failed: {exc}")
        return 1
    except TranscriptionError as exc:
        logging.exception("Transcription failed")
        print(f"Transcription failed: {exc}")
        return 1
    except DiarizationError as exc:
        logging.exception("Speaker diarization failed")
        print(f"Speaker diarization failed: {exc}")
        return 1
    except TranscriptMergeError as exc:
        logging.exception("Transcript merge failed")
        print(f"Transcript merge failed: {exc}")
        return 1
    except PipelineError as exc:
        logging.exception("Full pipeline failed")
        print(f"Full pipeline failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
