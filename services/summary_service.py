import re
from collections import Counter
from pathlib import Path

import config


class SummaryError(RuntimeError):
    pass


STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "we",
    "were",
    "will",
    "with",
    "you",
    "your",
}


def prepare_english_for_summary(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^\[\d{2}:\d{2}:\d{2}\s+-\s+\d{2}:\d{2}:\d{2}\]\s*[^:]+:\s*$", line):
            continue
        if line == "[Overlap uncertain]":
            continue
        lines.append(line)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _word_scores(sentences: list[str]) -> Counter[str]:
    words = re.findall(r"[A-Za-z][A-Za-z']+", " ".join(sentences).lower())
    return Counter(word for word in words if word not in STOP_WORDS and len(word) > 2)


def _rank_sentences(sentences: list[str]) -> list[tuple[int, float, str]]:
    scores = _word_scores(sentences)
    if not scores:
        return [(index, 1.0, sentence) for index, sentence in enumerate(sentences)]

    ranked = []
    for index, sentence in enumerate(sentences):
        words = re.findall(r"[A-Za-z][A-Za-z']+", sentence.lower())
        if not words:
            score = 0.0
        else:
            score = sum(scores[word] for word in words if word not in STOP_WORDS) / max(len(words), 1)
        ranked.append((index, score, sentence))
    return ranked


def summarize_text(text: str, max_sentences: int) -> str:
    sentences = split_sentences(text)
    if not sentences:
        raise SummaryError("No English text is available to summarize.")

    if len(sentences) <= max_sentences:
        return "\n".join(sentences)

    ranked = sorted(_rank_sentences(sentences), key=lambda item: item[1], reverse=True)
    selected_indexes = sorted(index for index, _score, _sentence in ranked[:max_sentences])
    return "\n".join(sentences[index] for index in selected_indexes)


def create_summary_files(
    english_text: str,
    output_dir: Path | None = None,
    short_sentences: int = 5,
    detailed_sentences: int = 14,
) -> tuple[Path, Path]:
    output_dir = Path(output_dir or config.OUTPUTS_DIR).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_source = prepare_english_for_summary(english_text)
    short_summary = summarize_text(summary_source, max_sentences=short_sentences)
    detailed_summary = summarize_text(summary_source, max_sentences=detailed_sentences)

    summary_path = output_dir / "summary.txt"
    detailed_path = output_dir / "detailed_summary.txt"

    summary_path.write_text(short_summary.strip() + "\n", encoding="utf-8")
    detailed_path.write_text(detailed_summary.strip() + "\n", encoding="utf-8")

    return summary_path, detailed_path
