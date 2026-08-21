from pathlib import Path

import config


def ensure_project_dirs() -> None:
    for directory in (
        config.MODELS_DIR,
        config.WHISPER_MODELS_DIR,
        config.PYANNOTE_SEGMENTATION_DIR,
        config.TRANSLATION_MODELS_DIR,
        config.TRANSLATION_PACKAGES_DIR,
        config.TRANSLATION_DATA_HOME,
        config.UPLOADS_DIR,
        config.TEMP_DIR,
        config.OUTPUTS_DIR,
        config.LOGS_DIR,
        config.HISTORY_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def validate_audio_file(path: Path) -> Path:
    resolved = Path(path).expanduser().resolve()

    if not resolved.exists():
        raise FileNotFoundError(f"Audio file not found: {resolved}")

    if not resolved.is_file():
        raise ValueError(f"Audio path is not a file: {resolved}")

    if resolved.suffix.lower() not in config.SUPPORTED_AUDIO_EXTENSIONS:
        supported = ", ".join(sorted(config.SUPPORTED_AUDIO_EXTENSIONS))
        raise ValueError(f"Unsupported audio type '{resolved.suffix}'. Supported: {supported}")

    return resolved


def safe_delete_file(path: Path) -> None:
    resolved = Path(path).resolve()
    if resolved.exists() and resolved.is_file():
        resolved.unlink()


def cleanup_temp_file(path: Path) -> bool:
    return cleanup_work_file(path, allowed_roots=(config.TEMP_DIR,))


def cleanup_work_file(path: Path, allowed_roots: tuple[Path, ...] = (config.TEMP_DIR, config.UPLOADS_DIR)) -> bool:
    if not config.DELETE_TEMP_FILES:
        return False

    resolved = Path(path).resolve()
    if resolved.name == ".gitkeep":
        return False

    is_allowed = False
    for root in allowed_roots:
        root = root.resolve()
        try:
            is_allowed = resolved.is_relative_to(root)
        except AttributeError:
            is_allowed = str(resolved).startswith(str(root))
        if is_allowed:
            break

    if not is_allowed or not resolved.is_file():
        return False

    resolved.unlink()
    return True
