import logging
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

import config
from services.pipeline_service import PipelineError, run_full_pipeline
from services.history_service import (
    HistoryError,
    get_history,
    get_history_file,
    get_history_source_audio,
    list_history,
    save_completed_job,
    update_history_translation,
)
from services.audio_translation_service import AudioTranslationError, translate_audio_to_speaker_english
from services.local_llm_service import LocalLLMError, refine_translation_and_summary
from services.summary_service import SummaryError, create_summary_files
from services.translation_service import TranslationError, translate_text_to_english
from utils.file_utils import cleanup_work_file, ensure_project_dirs
from utils.timestamps import format_duration


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 * 1024

OUTPUT_FILES = {
    "clean": config.OUTPUTS_DIR / "clean_transcription.txt",
    "timestamp": config.OUTPUTS_DIR / "timestamp_transcription.txt",
    "speaker": config.OUTPUTS_DIR / "speaker_transcription.txt",
    "timeline": config.OUTPUTS_DIR / "speaker_timeline.txt",
    "english": config.OUTPUTS_DIR / "english_translation.txt",
    "summary": config.OUTPUTS_DIR / "summary.txt",
    "detailed_summary": config.OUTPUTS_DIR / "detailed_summary.txt",
}


@dataclass
class JobState:
    id: str | None = None
    status: str = "idle"
    messages: list[str] = field(default_factory=list)
    error: str | None = None
    transcript: str = ""
    translation: str = ""
    summary: str = ""
    detailed_summary: str = ""
    elapsed_seconds: float = 0.0
    outputs: dict[str, str] = field(default_factory=dict)
    history_id: str | None = None


state = JobState()
job_lock = threading.Lock()


def configure_logging() -> None:
    ensure_project_dirs()
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(config.LOGS_DIR / "web.log", encoding="utf-8")],
    )


def update_message(message: str) -> None:
    with job_lock:
        state.messages.append(message)


def allowed_audio(filename: str) -> bool:
    return Path(filename).suffix.lower() in config.SUPPORTED_AUDIO_EXTENSIONS


def current_outputs() -> dict[str, str]:
    return {
        key: f"/download/{key}"
        for key, path in OUTPUT_FILES.items()
        if path.is_file()
    }


def translate_history_or_text(
    history_id: str | None,
    transcript: str,
    model_name: str | None = None,
    language_mode: str | None = None,
) -> tuple[str, str, str]:
    translated_path = None
    if history_id:
        source_audio = get_history_source_audio(history_id, missing_ok=True)
        if model_name is None or language_mode is None:
            settings = get_history(history_id).get("settings", {})
            model_name = model_name or settings.get("model")
            language_mode = language_mode or settings.get("language", "ur")
        if source_audio is None:
            raise AudioTranslationError(
                "This saved job has no original audio, so meaningful English translation cannot be regenerated. "
                "Upload the audio again with Speakers set to 3."
            )
        if source_audio is not None:
            timeline_path = get_history_file(history_id, "timeline")
            translated_path = translate_audio_to_speaker_english(
                source_audio,
                timeline_path,
                model_name=model_name,
                language_mode=language_mode,
                local_files_only=True,
                output_dir=config.OUTPUTS_DIR,
                progress=update_message,
            )

    if translated_path is not None:
        translated = translated_path.read_text(encoding="utf-8").strip()
    else:
        translated = translate_text_to_english(transcript)
        output_path = config.OUTPUTS_DIR / "english_translation.txt"
        output_path.write_text(translated + "\n", encoding="utf-8")

    if config.LOCAL_LLM_ENABLED:
        update_message("Refining English translation and summaries with local LLM...")
        llm_result = refine_translation_and_summary(
            original_transcript=transcript,
            rough_english_translation=translated,
        )
        translated = llm_result.translation
        summary_text = llm_result.summary
        detailed_summary_text = llm_result.detailed_summary

        (config.OUTPUTS_DIR / "english_translation.txt").write_text(
            translated.strip() + "\n",
            encoding="utf-8",
        )
        (config.OUTPUTS_DIR / "summary.txt").write_text(
            summary_text.strip() + "\n",
            encoding="utf-8",
        )
        (config.OUTPUTS_DIR / "detailed_summary.txt").write_text(
            detailed_summary_text.strip() + "\n",
            encoding="utf-8",
        )
    else:
        summary_path, detailed_summary_path = create_summary_files(translated)
        summary_text = summary_path.read_text(encoding="utf-8")
        detailed_summary_text = detailed_summary_path.read_text(encoding="utf-8")
    return translated, summary_text, detailed_summary_text


def process_job(
    job_id: str,
    upload_path: Path,
    language: str,
    model: str,
    speakers: str,
    speaker_threshold: float,
    original_filename: str,
) -> None:
    started = perf_counter()
    try:
        stale_translation = config.OUTPUTS_DIR / "english_translation.txt"
        if stale_translation.is_file():
            stale_translation.unlink()
        for stale_name in ("summary.txt", "detailed_summary.txt"):
            stale_path = config.OUTPUTS_DIR / stale_name
            if stale_path.is_file():
                stale_path.unlink()

        result = run_full_pipeline(
            upload_path,
            model_name=model,
            language_mode=language,
            local_files_only=True,
            speaker_count=speakers,
            cluster_threshold=speaker_threshold,
            progress=update_message,
        )
        transcript_path = result.speaker_transcript.speaker_transcript_path
        transcript = transcript_path.read_text(encoding="utf-8") if transcript_path.is_file() else ""

        history_entry = save_completed_job(
            job_id=job_id,
            original_filename=original_filename,
            settings={
                "language": language,
                "model": model,
                "speakers": speakers,
                "speaker_threshold": speaker_threshold,
            },
            elapsed_seconds=perf_counter() - started,
            source_audio_path=upload_path,
        )

        if config.DELETE_TEMP_FILES:
            cleanup_work_file(upload_path)

        with job_lock:
            if state.id == job_id:
                state.status = "completed"
                state.transcript = transcript
                state.translation = ""
                state.summary = ""
                state.detailed_summary = ""
                state.elapsed_seconds = perf_counter() - started
                state.outputs = current_outputs()
                state.history_id = history_entry["id"]
                state.messages.append(f"Completed in {format_duration(state.elapsed_seconds)}")
    except PipelineError as exc:
        logging.exception("Pipeline job failed")
        with job_lock:
            if state.id == job_id:
                state.status = "failed"
                state.error = str(exc)
                state.elapsed_seconds = perf_counter() - started
    except Exception as exc:
        logging.exception("Unexpected web job failure")
        with job_lock:
            if state.id == job_id:
                state.status = "failed"
                state.error = "Processing failed. See logs/web.log for details."
                state.elapsed_seconds = perf_counter() - started


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/jobs")
def create_job():
    ensure_project_dirs()

    with job_lock:
        if config.MAX_CONCURRENT_JOBS == 1 and state.status == "running":
            return jsonify({"error": "A transcription job is already running."}), 409

    file = request.files.get("audio")
    if file is None or not file.filename:
        return jsonify({"error": "Choose an audio file first."}), 400

    if not allowed_audio(file.filename):
        return jsonify({"error": "Unsupported audio type."}), 400

    language = request.form.get("language", "ur")
    model = request.form.get("model", "small")
    speakers = request.form.get("speakers", "auto")
    custom_speakers = request.form.get("custom_speakers", "").strip()
    threshold = float(request.form.get("speaker_threshold", config.SPEAKER_CLUSTER_THRESHOLD))

    if speakers == "custom":
        speakers = custom_speakers

    if language not in {"auto", "ur", "en"}:
        return jsonify({"error": "Invalid language option."}), 400

    if model not in {"small", "medium"}:
        return jsonify({"error": "Invalid Whisper model option."}), 400

    safe_name = secure_filename(file.filename) or "audio"
    job_id = uuid.uuid4().hex
    upload_path = config.UPLOADS_DIR / f"{job_id}_{safe_name}"
    file.save(upload_path)

    with job_lock:
        state.id = job_id
        state.status = "running"
        state.messages = ["File uploaded"]
        state.error = None
        state.transcript = ""
        state.translation = ""
        state.summary = ""
        state.detailed_summary = ""
        state.elapsed_seconds = 0.0
        state.outputs = {}
        state.history_id = None

    worker = threading.Thread(
        target=process_job,
        args=(job_id, upload_path, language, model, speakers, threshold, file.filename),
        daemon=True,
    )
    worker.start()

    return jsonify({"job_id": job_id})


@app.get("/api/jobs/<job_id>")
def get_job(job_id: str):
    with job_lock:
        if state.id != job_id:
            return jsonify({"error": "Job not found."}), 404

        return jsonify(
            {
                "id": state.id,
                "status": state.status,
                "messages": state.messages,
                "error": state.error,
                "transcript": state.transcript,
                "translation": state.translation,
                "summary": state.summary,
                "detailed_summary": state.detailed_summary,
                "elapsed": format_duration(state.elapsed_seconds),
                "outputs": state.outputs,
                "history_id": state.history_id,
            }
        )


@app.post("/api/jobs/<job_id>/translate")
def translate_job(job_id: str):
    with job_lock:
        if state.id != job_id:
            return jsonify({"error": "Job not found."}), 404
        if state.status != "completed":
            return jsonify({"error": "Complete a transcription job first."}), 409
        transcript = state.transcript
        history_id = state.history_id

    try:
        translated, summary_text, detailed_summary_text = translate_history_or_text(
            history_id,
            transcript,
            model_name=None,
            language_mode=None,
        )
        if history_id:
            update_history_translation(
                history_id,
                translated,
                summary_text=summary_text,
                detailed_summary_text=detailed_summary_text,
            )
    except TranslationError as exc:
        logging.exception("Translation failed")
        return jsonify({"error": str(exc)}), 500
    except AudioTranslationError as exc:
        logging.warning("Audio translation unavailable: %s", exc)
        return jsonify({"error": str(exc)}), 409
    except SummaryError as exc:
        logging.exception("Summary failed")
        return jsonify({"error": str(exc)}), 500
    except LocalLLMError as exc:
        logging.exception("Local LLM refinement failed")
        return jsonify({"error": str(exc)}), 500
    except HistoryError as exc:
        logging.exception("History translation update failed")
        return jsonify({"error": str(exc)}), 500

    with job_lock:
        if state.id == job_id:
            state.translation = translated
            state.summary = summary_text
            state.detailed_summary = detailed_summary_text
            state.outputs = current_outputs()

    return jsonify(
        {
            "translation": translated,
            "summary": summary_text,
            "detailed_summary": detailed_summary_text,
            "download": "/download/english",
            "summary_download": "/download/summary",
            "detailed_summary_download": "/download/detailed_summary",
        }
    )


@app.post("/api/history/<job_id>/translate")
def translate_history_job(job_id: str):
    try:
        item = get_history(job_id)
        transcript = item.get("transcript", "")
        settings = item.get("settings", {})
        translated, summary_text, detailed_summary_text = translate_history_or_text(
            job_id,
            transcript,
            model_name=settings.get("model"),
            language_mode=settings.get("language", "ur"),
        )
        update_history_translation(
            job_id,
            translated,
            summary_text=summary_text,
            detailed_summary_text=detailed_summary_text,
        )
        updated = get_history(job_id)
    except AudioTranslationError as exc:
        logging.warning("History audio translation unavailable: %s", exc)
        return jsonify({"error": str(exc)}), 409
    except (HistoryError, TranslationError, SummaryError, LocalLLMError) as exc:
        logging.exception("History translation failed")
        return jsonify({"error": str(exc)}), 500

    return jsonify(
        {
            "translation": translated,
            "summary": summary_text,
            "detailed_summary": detailed_summary_text,
            "outputs": updated["outputs"],
        }
    )


@app.get("/api/history")
def history_list():
    try:
        return jsonify({"items": list_history()})
    except HistoryError as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/history/<job_id>")
def history_detail(job_id: str):
    try:
        return jsonify(get_history(job_id))
    except HistoryError as exc:
        return jsonify({"error": str(exc)}), 404


@app.get("/download/<kind>")
def download(kind: str):
    path = OUTPUT_FILES.get(kind)
    if path is None or not path.is_file():
        return jsonify({"error": "File not found."}), 404
    return send_file(path, as_attachment=True, download_name=path.name)


@app.get("/history/<job_id>/download/<kind>")
def history_download(job_id: str, kind: str):
    try:
        path = get_history_file(job_id, kind)
    except HistoryError as exc:
        return jsonify({"error": str(exc)}), 404
    return send_file(path, as_attachment=True, download_name=path.name)


if __name__ == "__main__":
    configure_logging()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
