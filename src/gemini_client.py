"""Stage 5: transcription, speaker tone, and rubric-based scoring via
Gemini — plus the B2 (naive) and M2 (transcribe-then-score) variants used
by evaluation/run_experiments.py's method comparison.

evaluate_call() (M1) is what the real pipeline uses: one structured
generate_content call that returns a transcript (Agent/Customer turns),
each side's tone, and a rubric score. evaluate_call_naive() (B2) and
evaluate_call_transcribe_then_score() (M2) exist only to produce
comparison data for run_experiments.py — the real `transcribe` pipeline
command still only calls evaluate_call().
"""
import logging
import time
from pathlib import Path

from google import genai
from google.genai import errors, types

from src import config, usage_tracker
from src.prompts import (
    CallEvaluation,
    NaiveCallEvaluation,
    ScoreFromTranscript,
    TranscriptionResult,
    build_naive_prompt,
    build_rubric_prompt,
    build_score_from_transcript_prompt,
    build_transcribe_prompt,
)

logger = logging.getLogger("callgrade")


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


def _generate_structured(client: genai.Client, model: str, contents: list, response_schema, max_retries: int, label: str):
    """Shared retry-with-backoff logic for every structured Gemini call
    (M1/B2/M2's two steps): 503/5xx and 429 are transient and worth
    retrying, anything else surfaces immediately."""
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=response_schema,
                ),
            )
            usage_tracker.record_call(model=model, usage=response.usage_metadata, success=True)
            return response.parsed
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


def evaluate_call(
    client: genai.Client,
    audio_path: Path,
    model: str = "gemini-3.8-flash",
    max_retries: int = 4,
    file_processing_timeout_sec: int = 120,
) -> CallEvaluation:
    """M1: rubric prompt, one Gemini call, full structured breakdown."""
    uploaded = _upload_and_wait(client, audio_path, file_processing_timeout_sec)
    try:
        return _generate_structured(
            client, model, [uploaded, build_rubric_prompt()], CallEvaluation, max_retries, label=audio_path.name
        )
    finally:
        _delete_file_quietly(client, uploaded)


def evaluate_call_naive(
    client: genai.Client,
    audio_path: Path,
    model: str = "gemini-3.8-flash",
    max_retries: int = 4,
    file_processing_timeout_sec: int = 120,
) -> NaiveCallEvaluation:
    """B2: naive prompt, one Gemini call, no rubric breakdown — a
    deliberately weak LLM baseline for the method comparison."""
    uploaded = _upload_and_wait(client, audio_path, file_processing_timeout_sec)
    try:
        return _generate_structured(
            client, model, [uploaded, build_naive_prompt()], NaiveCallEvaluation, max_retries, label=audio_path.name
        )
    finally:
        _delete_file_quietly(client, uploaded)


def evaluate_call_transcribe_then_score(
    client: genai.Client,
    audio_path: Path,
    model: str = "gemini-3.8-flash",
    max_retries: int = 4,
    file_processing_timeout_sec: int = 120,
) -> tuple[TranscriptionResult, ScoreFromTranscript]:
    """M2: two Gemini calls — transcribe the audio, then score the
    transcript text alone (no audio, no prosody) — an ablation measuring
    what scoring from text alone costs against M1's single audio call.
    The uploaded file is only needed for the first (transcription) call."""
    uploaded = _upload_and_wait(client, audio_path, file_processing_timeout_sec)
    try:
        transcription = _generate_structured(
            client, model, [uploaded, build_transcribe_prompt()], TranscriptionResult, max_retries,
            label=f"{audio_path.name} (transcribe)",
        )
    finally:
        _delete_file_quietly(client, uploaded)

    score = _generate_structured(
        client, model, [build_score_from_transcript_prompt(transcription.transcript)], ScoreFromTranscript,
        max_retries, label=f"{audio_path.name} (score)",
    )
    return transcription, score
