"""Gemini calls for the four methods: B2, M1, M2 (two requests) and M3. Each returns
the parsed answer as a plain dict of levels; validation and points happen elsewhere."""
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from google import genai
from google.genai import errors, types

from src import config, usage_tracker
from src.prompts import TranscriptOnly, build_schema, instruction, reference_parts, regrade_request

logger = logging.getLogger("callgrade")

# shortcut: free-tier limits of gemini-3.5-flash-lite, hard-coded; move to settings.ini if the model or tier changes
RPM_LIMIT, RPD_LIMIT = 15, 500
SENT_LOG = config.LOGS_DIR / "gemini_requests.log"  # one line per request sent: "<utc iso time> <model>"
PACIFIC = ZoneInfo("America/Los_Angeles")  # Google resets the daily quota at midnight Pacific time

_quota_lock = threading.Lock()  # one check at a time, so parallel requests cannot pass the limit together


class DailyLimitReached(Exception):
    pass


def _wait_for_quota(model: str) -> None:
    """Sleep until one more request fits in RPM_LIMIT per 60 s; raise DailyLimitReached once RPD_LIMIT
    requests went out today. Counts from SENT_LOG, so separate runs share the budget."""
    sent = []
    if SENT_LOG.exists():
        for line in SENT_LOG.read_text(encoding="utf-8").splitlines():
            ts, _, m = line.partition(" ")
            if m == model:
                sent.append(datetime.fromisoformat(ts))
    now = datetime.now(timezone.utc)
    today = now.astimezone(PACIFIC).date()
    if sum(t.astimezone(PACIFIC).date() == today for t in sent) >= RPD_LIMIT:
        raise DailyLimitReached(f"{RPD_LIMIT} requests already sent today for {model}. Run again after midnight Pacific time.")
    recent = sorted(t for t in sent if (now - t).total_seconds() < 60)
    if len(recent) >= RPM_LIMIT:
        wait = 60 - (now - recent[-RPM_LIMIT]).total_seconds() + 1
        logger.info(f"RPM limit: waiting {wait:.0f}s")
        time.sleep(wait)
    SENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(SENT_LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()} {model}\n")


def get_client() -> genai.Client:
    api_key = config.get_gemini_api_key()
    if not api_key:
        raise RuntimeError("Gemini API key not set. Run: python -m src.main set-gemini-key")
    return genai.Client(api_key=api_key)


def _upload_and_wait(client: genai.Client, audio_path: Path, file_processing_timeout_sec: int = 120) -> types.File:
    uploaded = client.files.upload(file=str(audio_path))
    deadline = time.time() + file_processing_timeout_sec
    while uploaded.state == types.FileState.PROCESSING and time.time() < deadline:
        time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)
    if uploaded.state != types.FileState.ACTIVE:
        raise RuntimeError(f"File {audio_path.name} did not become ACTIVE (state={uploaded.state}).")
    return uploaded


def _delete_file_quietly(client: genai.Client, uploaded: types.File) -> None:
    try:
        client.files.delete(name=uploaded.name)
    except Exception:
        pass


def _generate_structured(client, model, contents, system_instruction, response_schema, max_retries, label, temperature=None):
    """Retry-with-backoff for every structured call: 5xx and 429 are transient,
    anything else surfaces immediately."""
    last_error = None
    for attempt in range(1, max_retries + 1):
        with _quota_lock:
            _wait_for_quota(model)  # every attempt counts, retries included
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                    temperature=temperature,
                ),
            )
            usage_tracker.record_call(model=model, usage=response.usage_metadata, success=True)
            if response.parsed is None:
                raise RuntimeError(f"{label}: Gemini returned no usable answer.")
            return response.parsed.model_dump()
        except errors.ServerError as e:
            usage_tracker.record_call(model=model, success=False, error=str(e))
            last_error = e
            if attempt < max_retries:
                wait = 10 * attempt
                logger.warning(f"{label}: Gemini busy (attempt {attempt}/{max_retries}), retrying in {wait}s: {e}")
                time.sleep(wait)
        except errors.ClientError as e:
            usage_tracker.record_call(model=model, success=False, error=str(e))
            if getattr(e, "code", None) != 429:
                raise
            last_error = e
            if attempt < max_retries:
                wait = 15 * attempt
                logger.warning(f"{label}: rate limited (attempt {attempt}/{max_retries}), retrying in {wait}s: {e}")
                time.sleep(wait)
    raise last_error


def evaluate(client, audio_path: Path, k, method: str, *, model: str, max_retries: int,
             timeout_sec: int, features_text: str | None = None, agent_type: str = "unknown") -> dict:
    """Grade one call with B2, M1, M2 or M3 and return the answer as a dict."""
    uploaded = _upload_and_wait(client, audio_path, timeout_sec)
    name = audio_path.name
    try:
        if method == "M2":
            heard = _generate_structured(
                client, model, [uploaded], instruction(k, "M2-transcribe"), TranscriptOnly,
                max_retries, f"{name} (transcribe)",
            )
            graded = _generate_structured(
                client, model, [*reference_parts(k), f"Transcript:\n{heard['transcript']}"],
                instruction(k, "M2-grade", agent_type=agent_type), build_schema(k, with_transcript=False), max_retries, f"{name} (grade)",
            )
            return {**graded, **heard}
        if method == "B2":
            schema, contents = build_schema(k, with_transcript=False, with_evidence=False), [uploaded]
        else:
            schema, contents = build_schema(k), [*reference_parts(k), uploaded]
        return _generate_structured(
            client, model, contents, instruction(k, method, features_text, agent_type), schema, max_retries, name
        )
    finally:
        _delete_file_quietly(client, uploaded)


def regrade(client, transcript: str, k, step: str, *, model: str, max_retries: int, agent_type: str, label: str) -> dict:
    """Grade a saved transcript with one step of the improvement round, at temperature 0. Sends no audio."""
    text, schema = regrade_request(k, step, agent_type)
    return _generate_structured(
        client, model, [*reference_parts(k), f"Transcript:\n{transcript}"], text, schema, max_retries, label, temperature=0,
    )
