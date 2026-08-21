import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import config
from utils.file_utils import ensure_project_dirs
from utils.timestamps import format_duration


HISTORY_OUTPUT_FILES = {
    "clean": "clean_transcription.txt",
    "timestamp": "timestamp_transcription.txt",
    "speaker": "speaker_transcription.txt",
    "timeline": "speaker_timeline.txt",
    "english": "english_translation.txt",
    "summary": "summary.txt",
    "detailed_summary": "detailed_summary.txt",
}
HISTORY_SOURCE_AUDIO_PREFIX = "source_audio"


class HistoryError(RuntimeError):
    pass


def _read_index() -> list[dict[str, Any]]:
    ensure_project_dirs()
    if not config.HISTORY_INDEX_PATH.is_file():
        return []

    try:
        return json.loads(config.HISTORY_INDEX_PATH.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise HistoryError("History index is corrupt.") from exc


def _write_index(entries: list[dict[str, Any]]) -> None:
    ensure_project_dirs()
    temp_path = config.HISTORY_INDEX_PATH.with_suffix(".json.tmp")
    temp_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(config.HISTORY_INDEX_PATH)


def _history_dir(job_id: str) -> Path:
    if not job_id or any(char in job_id for char in "\\/:*?\"<>|"):
        raise HistoryError("Invalid history job id.")
    return config.HISTORY_DIR / job_id


def _download_links(job_id: str, job_dir: Path) -> dict[str, str]:
    return {
        kind: f"/history/{job_id}/download/{kind}"
        for kind, filename in HISTORY_OUTPUT_FILES.items()
        if (job_dir / filename).is_file()
    }


def _upsert_entry(entry: dict[str, Any]) -> None:
    entries = [item for item in _read_index() if item.get("id") != entry["id"]]
    entries.insert(0, entry)
    _write_index(entries[:100])


def save_completed_job(
    job_id: str,
    original_filename: str,
    settings: dict[str, Any],
    elapsed_seconds: float,
    source_audio_path: Path | None = None,
) -> dict[str, Any]:
    ensure_project_dirs()
    job_dir = _history_dir(job_id)
    job_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, str] = {}
    for kind, filename in HISTORY_OUTPUT_FILES.items():
        source = config.OUTPUTS_DIR / filename
        if source.is_file():
            shutil.copy2(source, job_dir / filename)
            outputs[kind] = f"/history/{job_id}/download/{kind}"

    source_audio_file = ""
    if source_audio_path is not None:
        source_audio = Path(source_audio_path).resolve()
        if source_audio.is_file():
            source_audio_file = f"{HISTORY_SOURCE_AUDIO_PREFIX}{source_audio.suffix.lower()}"
            shutil.copy2(source_audio, job_dir / source_audio_file)

    speaker_path = job_dir / HISTORY_OUTPUT_FILES["speaker"]
    transcript = speaker_path.read_text(encoding="utf-8") if speaker_path.is_file() else ""

    entry = {
        "id": job_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "filename": original_filename,
        "settings": settings,
        "elapsed": format_duration(elapsed_seconds),
        "outputs": outputs,
        "has_translation": (job_dir / HISTORY_OUTPUT_FILES["english"]).is_file(),
        "has_source_audio": bool(source_audio_file),
        "source_audio_file": source_audio_file,
        "preview": transcript[:240],
    }
    _upsert_entry(entry)
    return entry


def update_history_translation(
    job_id: str,
    translated_text: str,
    summary_text: str | None = None,
    detailed_summary_text: str | None = None,
) -> dict[str, Any]:
    job_dir = _history_dir(job_id)
    if not job_dir.is_dir():
        raise HistoryError("History entry not found.")

    output_path = job_dir / HISTORY_OUTPUT_FILES["english"]
    output_path.write_text(translated_text.strip() + "\n", encoding="utf-8")

    if summary_text:
        (job_dir / HISTORY_OUTPUT_FILES["summary"]).write_text(
            summary_text.strip() + "\n",
            encoding="utf-8",
        )
    if detailed_summary_text:
        (job_dir / HISTORY_OUTPUT_FILES["detailed_summary"]).write_text(
            detailed_summary_text.strip() + "\n",
            encoding="utf-8",
        )

    entries = _read_index()
    updated: dict[str, Any] | None = None
    for entry in entries:
        if entry.get("id") == job_id:
            entry["has_translation"] = True
            entry["has_summary"] = bool(summary_text)
            entry["outputs"] = _download_links(job_id, job_dir)
            updated = entry
            break

    if updated is None:
        raise HistoryError("History entry not found.")

    _write_index(entries)
    return updated


def list_history() -> list[dict[str, Any]]:
    return _read_index()


def get_history(job_id: str) -> dict[str, Any]:
    job_dir = _history_dir(job_id)
    entries = _read_index()
    entry = next((item for item in entries if item.get("id") == job_id), None)
    if entry is None or not job_dir.is_dir():
        raise HistoryError("History entry not found.")

    speaker_path = job_dir / HISTORY_OUTPUT_FILES["speaker"]
    english_path = job_dir / HISTORY_OUTPUT_FILES["english"]
    summary_path = job_dir / HISTORY_OUTPUT_FILES["summary"]
    detailed_summary_path = job_dir / HISTORY_OUTPUT_FILES["detailed_summary"]

    return {
        **entry,
        "transcript": speaker_path.read_text(encoding="utf-8") if speaker_path.is_file() else "",
        "translation": english_path.read_text(encoding="utf-8") if english_path.is_file() else "",
        "summary": summary_path.read_text(encoding="utf-8") if summary_path.is_file() else "",
        "detailed_summary": (
            detailed_summary_path.read_text(encoding="utf-8")
            if detailed_summary_path.is_file()
            else ""
        ),
        "outputs": _download_links(job_id, job_dir),
        "has_source_audio": bool(get_history_source_audio(job_id, missing_ok=True)),
    }


def get_history_source_audio(job_id: str, missing_ok: bool = False) -> Path | None:
    job_dir = _history_dir(job_id)
    if not job_dir.is_dir():
        if missing_ok:
            return None
        raise HistoryError("History entry not found.")

    for path in job_dir.iterdir():
        if path.is_file() and path.stem == HISTORY_SOURCE_AUDIO_PREFIX:
            return path

    if missing_ok:
        return None
    raise HistoryError("Original audio was not saved for this history entry. Re-run the job from audio.")


def get_history_file(job_id: str, kind: str) -> Path:
    filename = HISTORY_OUTPUT_FILES.get(kind)
    if filename is None:
        raise HistoryError("Unknown history file type.")

    path = _history_dir(job_id) / filename
    if not path.is_file():
        raise HistoryError("History file not found.")
    return path
