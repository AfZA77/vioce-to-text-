import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

import config


class LocalLLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class LocalLLMResult:
    translation: str
    summary: str
    detailed_summary: str


SYSTEM_PROMPT = """You are an expert Urdu, Hindi, Punjabi, and English call transcript translator and summarizer.

The input may contain speech-to-text mistakes. Correct obvious mistakes using context:
- "sheets" or "suites" usually means "seats"
- "state" may mean "station", "city", "stop", or "destination"
- "mobile application app" means "mobile app"
- preserve numbers, fares, dates, times, booking IDs, seat numbers, route names, and payment methods

Rules:
- Translate and clean the full call into natural English.
- Keep timestamps and speakers when present.
- Do not copy broken filler phrases unless they are necessary.
- Do not invent missing facts.
- Use [unclear] where the source is uncertain.
- The short summary must describe the actual topic and outcome of the call, not repeated transcript fragments.
- Return only the requested sections.
"""


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def _section(text: str, name: str, next_names: tuple[str, ...]) -> str:
    next_pattern = "|".join(re.escape(next_name) for next_name in next_names)
    if next_pattern:
        pattern = rf"{re.escape(name)}\s*:\s*(.*?)(?=\n\s*(?:{next_pattern})\s*:|\Z)"
    else:
        pattern = rf"{re.escape(name)}\s*:\s*(.*)\Z"
    match = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _parse_response(content: str) -> LocalLLMResult:
    content = _strip_thinking(content)
    translation = _section(content, "English Translation", ("Short Summary", "Detailed Summary", "Key Details"))
    summary = _section(content, "Short Summary", ("Detailed Summary", "Key Details"))
    detailed_summary = _section(content, "Detailed Summary", ("Key Details",))
    key_details = _section(content, "Key Details", ())

    if key_details:
        detailed_summary = (detailed_summary + "\n\nKey Details:\n" + key_details).strip()

    if not translation or not summary:
        raise LocalLLMError("Local LLM response did not contain the expected translation and summary sections.")

    return LocalLLMResult(
        translation=translation,
        summary=summary,
        detailed_summary=detailed_summary or summary,
    )


def _ollama_chat(prompt: str) -> str:
    if config.LOCAL_LLM_PROVIDER != "ollama":
        raise LocalLLMError(f"Unsupported local LLM provider: {config.LOCAL_LLM_PROVIDER}")

    payload = {
        "model": config.LOCAL_LLM_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "options": {
            "temperature": config.LOCAL_LLM_TEMPERATURE,
            "top_p": 0.8,
            "num_ctx": config.LOCAL_LLM_CONTEXT_TOKENS,
        },
    }
    request = urllib.request.Request(
        f"{config.LOCAL_LLM_BASE_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=config.LOCAL_LLM_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise LocalLLMError(
            "Local LLM is not available. Start Ollama and pull the configured model "
            f"with: ollama pull {config.LOCAL_LLM_MODEL}"
        ) from exc
    except TimeoutError as exc:
        raise LocalLLMError("Local LLM timed out while refining the transcript.") from exc
    except json.JSONDecodeError as exc:
        raise LocalLLMError("Local LLM returned invalid JSON.") from exc

    content = body.get("message", {}).get("content", "")
    if not content:
        raise LocalLLMError("Local LLM returned an empty response.")
    return content


def refine_translation_and_summary(
    original_transcript: str,
    rough_english_translation: str,
) -> LocalLLMResult:
    if not rough_english_translation.strip() and not original_transcript.strip():
        raise LocalLLMError("No transcript text is available for local LLM refinement.")

    prompt = f"""/no_think
Return exactly this format:

English Translation:
...

Short Summary:
...

Detailed Summary:
...

Key Details:
- Route:
- Date/time:
- Fare:
- Seats:
- Booking/payment:
- Discount:

Original speaker transcript:
{original_transcript.strip() or "[not available]"}

Rough English translation from the local speech/translation pipeline:
{rough_english_translation.strip() or "[not available]"}
"""
    return _parse_response(_ollama_chat(prompt))
