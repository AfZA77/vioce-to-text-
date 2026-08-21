from pathlib import Path
import re

import argostranslate.package
import argostranslate.translate

import config
from utils.file_utils import ensure_project_dirs


class TranslationError(RuntimeError):
    pass


SPEAKER_HEADER_RE = re.compile(
    r"^\[(?P<time>\d{2}:\d{2}:\d{2}\s+-\s+\d{2}:\d{2}:\d{2})\]\s*(?P<speaker>[^:]+):\s*$"
)
TIMESTAMP_ONLY_RE = re.compile(r"^\[\d{2}:\d{2}:\d{2}\s+-\s+\d{2}:\d{2}:\d{2}\]\s*$")
ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06ff]")
PUNCTUATION_NOISE_RE = re.compile(r"^[\s.,!?;:'\"()\[\]\-\u060c\u06d4\u061f\u061b]+$")
MAX_TRANSLATION_CHARS = 900


def _normalize_source_text(text: str) -> str:
    replacements = {
        "\ufeff": "",
        "\u200c": " ",
        "\u200d": " ",
        "\u0640": "",
        "\u06be": "\u06c1",
        "\u064a": "\u06cc",
        "\u0643": "\u06a9",
        "\u0629": "\u06c1",
        "\u061f": "?",
        "\u06d4": ".",
        "\u060c": ",",
        "\u061b": ";",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(?:\s*\.\s*){2,}", ". ", text)
    return text.strip()


def _is_noise_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if stripped == "[Overlap uncertain]":
        return True
    if TIMESTAMP_ONLY_RE.match(stripped):
        return True
    if PUNCTUATION_NOISE_RE.match(stripped):
        return True
    return False


def _split_for_translation(text: str, max_chars: int = MAX_TRANSLATION_CHARS) -> list[str]:
    text = _normalize_source_text(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if current and len(current) + len(sentence) + 1 > max_chars:
            chunks.append(current)
            current = sentence
        elif len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(sentence[index : index + max_chars] for index in range(0, len(sentence), max_chars))
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def _translation_model():
    installed_languages = argostranslate.translate.get_installed_languages()
    from_language = next((language for language in installed_languages if language.code == "ur"), None)
    to_language = next((language for language in installed_languages if language.code == "en"), None)
    if from_language is None or to_language is None:
        return None
    return from_language.get_translation(to_language)


def _installed_urdu_to_english() -> bool:
    return _translation_model() is not None


def ensure_urdu_to_english_model_installed() -> None:
    ensure_project_dirs()

    if _installed_urdu_to_english():
        return

    if not config.URDU_TO_ENGLISH_MODEL_PATH.is_file():
        raise TranslationError(
            "Urdu-to-English translation model is missing. "
            f"Expected: {config.URDU_TO_ENGLISH_MODEL_PATH}"
        )

    try:
        argostranslate.package.install_from_path(config.URDU_TO_ENGLISH_MODEL_PATH)
    except Exception as exc:
        raise TranslationError("Could not install the local Urdu-to-English translation model.") from exc

    if not _installed_urdu_to_english():
        raise TranslationError("Urdu-to-English translation model installed but is not available.")


def _translate_plain_text(text: str) -> str:
    translation = _translation_model()
    if translation is None:
        raise TranslationError("Urdu-to-English translation model is not available.")

    translated_chunks = []
    for chunk in _split_for_translation(text):
        if ARABIC_SCRIPT_RE.search(chunk):
            translated_chunks.append(translation.translate(chunk).strip())
        else:
            translated_chunks.append(chunk.strip())
    return " ".join(chunk for chunk in translated_chunks if chunk).strip()


def _speaker_blocks(text: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    current_header: str | None = None
    current_lines: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        header_match = SPEAKER_HEADER_RE.match(line)
        if header_match:
            if current_header and current_lines:
                blocks.append((current_header, " ".join(current_lines)))
            current_header = line
            current_lines = []
            continue

        if current_header and not _is_noise_line(line):
            current_lines.append(line)

    if current_header and current_lines:
        blocks.append((current_header, " ".join(current_lines)))

    return blocks


def translate_transcript_to_english(text: str, preserve_speakers: bool = True) -> str:
    text = text.strip()
    if not text:
        raise TranslationError("No transcript text is available to translate.")

    ensure_urdu_to_english_model_installed()

    try:
        blocks = _speaker_blocks(text)
        if blocks:
            translated_blocks = []
            for header, source_text in blocks:
                translated_text = _translate_plain_text(source_text)
                if not translated_text:
                    continue
                if preserve_speakers:
                    translated_blocks.append(f"{header}\n{translated_text}")
                else:
                    translated_blocks.append(translated_text)
            return "\n\n".join(translated_blocks).strip()

        clean_lines = [
            line.strip()
            for line in text.splitlines()
            if not _is_noise_line(line.strip()) and not SPEAKER_HEADER_RE.match(line.strip())
        ]
        return _translate_plain_text(" ".join(clean_lines)).strip()
    except Exception as exc:
        raise TranslationError("Local Urdu-to-English translation failed.") from exc


def translate_text_to_english(text: str) -> str:
    return translate_transcript_to_english(text, preserve_speakers=True)


def translate_file_to_english(source_path: Path, output_path: Path | None = None) -> Path:
    source_path = Path(source_path).resolve()
    if not source_path.is_file():
        raise TranslationError(f"Transcript file not found: {source_path}")

    text = source_path.read_text(encoding="utf-8")
    translated = translate_text_to_english(text)

    output_path = Path(output_path or (config.OUTPUTS_DIR / "english_translation.txt")).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(translated + "\n", encoding="utf-8")
    return output_path
