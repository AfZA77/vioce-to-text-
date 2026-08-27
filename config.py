import os
from pathlib import Path


# Hardware profile for this machine:
# 4 logical CPU processors, 16 GB RAM, GTX 1660 SUPER 6 GB.
# Keep local transcription around 50% system utilization by default.
RESOURCE_PROFILE = "balanced_50_percent"
CPU_LOGICAL_PROCESSORS = 4
RESOURCE_CPU_THREADS = 2
MAX_CONCURRENT_JOBS = 1

os.environ.setdefault("OMP_NUM_THREADS", str(RESOURCE_CPU_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(RESOURCE_CPU_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(RESOURCE_CPU_THREADS))
os.environ.setdefault("NUMEXPR_NUM_THREADS", str(RESOURCE_CPU_THREADS))
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(RESOURCE_CPU_THREADS))


BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
WHISPER_MODELS_DIR = MODELS_DIR / "whisper"
PYANNOTE_SEGMENTATION_DIR = MODELS_DIR / "sherpa-onnx-pyannote-segmentation-3-0"
WESPEAKER_MODEL_PATH = MODELS_DIR / "wespeaker_en_voxceleb_resnet34.onnx"
TRANSLATION_MODELS_DIR = MODELS_DIR / "translation"
TRANSLATION_PACKAGES_DIR = TRANSLATION_MODELS_DIR / "packages"
TRANSLATION_DATA_HOME = TRANSLATION_MODELS_DIR / "data"
URDU_TO_ENGLISH_MODEL_PATH = TRANSLATION_MODELS_DIR / "translate-ur_en-1_9.argosmodel"

os.environ.setdefault("XDG_DATA_HOME", str(TRANSLATION_DATA_HOME))
os.environ.setdefault("ARGOS_PACKAGES_DIR", str(TRANSLATION_PACKAGES_DIR))
os.environ.setdefault("ARGOS_DEVICE_TYPE", "cpu")
os.environ.setdefault("ARGOS_INTER_THREADS", "1")
os.environ.setdefault("ARGOS_INTRA_THREADS", str(RESOURCE_CPU_THREADS))
os.environ.setdefault("ARGOS_BEAM_SIZE", "2")
os.environ.setdefault("ARGOS_STANZA_AVAILABLE", "0")
os.environ.setdefault("ARGOS_CHUNK_TYPE", "MINISBD")

UPLOADS_DIR = BASE_DIR / "uploads"
TEMP_DIR = BASE_DIR / "temp"
OUTPUTS_DIR = BASE_DIR / "outputs"
LOGS_DIR = BASE_DIR / "logs"
HISTORY_DIR = BASE_DIR / "history"
HISTORY_INDEX_PATH = HISTORY_DIR / "history.json"

WHISPER_MODEL_OPTIONS = ("small", "medium")
WHISPER_MODEL = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
# Applies to both small and medium models to keep CPU use near 50%.
WHISPER_CPU_THREADS = RESOURCE_CPU_THREADS
WHISPER_NUM_WORKERS = 1
WHISPER_LANGUAGE = "ur"
WHISPER_BEAM_SIZE = 2
WHISPER_TASK = "transcribe"
WHISPER_TEMPERATURE = 0.0
WHISPER_CONDITION_ON_PREVIOUS_TEXT = False
WHISPER_REPETITION_PENALTY = 1.15
WHISPER_NO_REPEAT_NGRAM_SIZE = 3
WHISPER_NO_SPEECH_THRESHOLD = 0.6
WHISPER_VAD_FILTER = True
WHISPER_VAD_PARAMETERS = {
    "min_silence_duration_ms": 400,
    "speech_pad_ms": 200,
}

SPEAKER_MODE = "auto"
SPEAKER_COUNT = None
SPEAKER_CLUSTER_THRESHOLD = 0.80
SPEAKER_NUM_THREADS = RESOURCE_CPU_THREADS
SPEAKER_PROVIDER = "cpu"
SPEAKER_MIN_DURATION_ON = 0.3
SPEAKER_MIN_DURATION_OFF = 0.5

TARGET_SAMPLE_RATE = 16000
DELETE_TEMP_FILES = True

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
LOG_LEVEL = "INFO"

# Local in-house LLM refinement for English translation and summaries.
# Requires Ollama running locally, for example:
#   ollama serve
#   ollama pull qwen3:14b
LOCAL_LLM_ENABLED = os.getenv("LOCAL_LLM_ENABLED", "1").strip().lower() not in {"0", "false", "no"}
LOCAL_LLM_PROVIDER = os.getenv("LOCAL_LLM_PROVIDER", "ollama")
LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "qwen3:14b")
LOCAL_LLM_TIMEOUT_SECONDS = int(os.getenv("LOCAL_LLM_TIMEOUT_SECONDS", "240"))
LOCAL_LLM_TEMPERATURE = float(os.getenv("LOCAL_LLM_TEMPERATURE", "0.2"))
LOCAL_LLM_CONTEXT_TOKENS = int(os.getenv("LOCAL_LLM_CONTEXT_TOKENS", "32768"))
