"""Prompt variants (and their structured-output schemas) for the three
methods in the comparison that call Gemini directly — see
PROJECT_STRUCTURE_AND_ARCHITECTURE.md section 2.3:

- B2 (naive): no rubric, no breakdown, just "score this call 0-39". Kept
  deliberately minimal — contrasting it against M1's structured output is
  the whole point of having it in the comparison.
- M1 (rubric): the full structured rubric prompt. gemini_client.py's
  evaluate_call() uses this one today.
- M2 (transcribe-then-score): splits M1 into two Gemini calls — transcribe
  the audio first, then score the transcript alone (no audio, no
  prosody) — to see what scoring from text alone costs against scoring
  directly from audio in one call.

Only the prompts/schemas live here; nothing here calls Gemini. B2 and M2
aren't wired into gemini_client.py yet — only M1 (RUBRIC_PROMPT_TEMPLATE /
CallEvaluation) is actually used by the pipeline today.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, create_model

from src.rubric import COMPANY_CONTEXT, MAX_TOTAL_SCORE, RUBRIC_CRITERIA, build_rubric_text

Tone = Literal["friendly", "neutral", "aggressive"]

# The Gemini Developer API's structured-output schema doesn't support
# open-ended dicts (dict[str, int] renders as "additionalProperties",
# which it rejects), so the score breakdown needs explicit named fields —
# built dynamically from the rubric so it stays in sync if the rubric
# criteria change.
ScoreBreakdown = create_model(
    "ScoreBreakdown",
    **{c["name"]: (int, ...) for c in RUBRIC_CRITERIA},
)


# ---------------------------------------------------------------------------
# B2: naive baseline
# ---------------------------------------------------------------------------

class NaiveCallEvaluation(BaseModel):
    total_score: int
    notes: str


NAIVE_PROMPT_TEMPLATE = """You are a call center quality analyst. Listen to this recorded call between \
a Customer and an Agent (it may be spoken in Sinhala, Tamil, English, or a mix). Score the call's \
overall quality from 0 to {max_total} (0 = very poor, {max_total} = excellent), and briefly explain \
the score in notes."""


def build_naive_prompt(max_total: int = MAX_TOTAL_SCORE) -> str:
    return NAIVE_PROMPT_TEMPLATE.format(max_total=max_total)


# ---------------------------------------------------------------------------
# M1: rubric prompt (used by gemini_client.evaluate_call() today)
# ---------------------------------------------------------------------------

class CallEvaluation(BaseModel):
    transcript: str
    customer_tone: Tone
    agent_tone: Tone
    score_breakdown: ScoreBreakdown
    total_score: int
    notes: str


RUBRIC_PROMPT_TEMPLATE = """You are a call center quality analyst reviewing a recorded call between a \
Customer and an Agent. The call may be spoken in Sinhala, Tamil, English, or a mix of these.

{company_context}

1. Transcribe the call, labeling each turn as "Agent:" or "Customer:" (English labels only — keep \
the actual speech in whatever language(s) it was spoken, do not translate it).
2. Classify the Customer's overall tone as exactly one of: friendly, neutral, aggressive.
3. Classify the Agent's overall tone as exactly one of: friendly, neutral, aggressive.
4. Score the call against this rubric:

{rubric_text}

For score_breakdown, return an integer for each criterion name above (0 to its max), total_score as \
their sum, and notes briefly justifying the scores."""


def build_rubric_prompt() -> str:
    return RUBRIC_PROMPT_TEMPLATE.format(company_context=COMPANY_CONTEXT, rubric_text=build_rubric_text())


# ---------------------------------------------------------------------------
# M2: transcribe-then-score (two Gemini calls)
# ---------------------------------------------------------------------------

class TranscriptionResult(BaseModel):
    transcript: str
    customer_tone: Tone
    agent_tone: Tone


class ScoreFromTranscript(BaseModel):
    score_breakdown: ScoreBreakdown
    total_score: int
    notes: str


TRANSCRIBE_PROMPT_TEMPLATE = """You are transcribing a recorded call between a Customer and an Agent for a \
call center. The call may be spoken in Sinhala, Tamil, English, or a mix of these.

1. Transcribe the call, labeling each turn as "Agent:" or "Customer:" (English labels only — keep \
the actual speech in whatever language(s) it was spoken, do not translate it).
2. Classify the Customer's overall tone as exactly one of: friendly, neutral, aggressive.
3. Classify the Agent's overall tone as exactly one of: friendly, neutral, aggressive."""


SCORE_FROM_TRANSCRIPT_PROMPT_TEMPLATE = """You are a call center quality analyst. Below is a transcript \
of a recorded call between a Customer and an Agent — there is no audio here, judge only from what was said.

{company_context}

Transcript:
{transcript}

Score the call against this rubric:

{rubric_text}

For score_breakdown, return an integer for each criterion name above (0 to its max), total_score as \
their sum, and notes briefly justifying the scores."""


def build_transcribe_prompt() -> str:
    return TRANSCRIBE_PROMPT_TEMPLATE


def build_score_from_transcript_prompt(transcript: str) -> str:
    return SCORE_FROM_TRANSCRIPT_PROMPT_TEMPLATE.format(
        company_context=COMPANY_CONTEXT, transcript=transcript, rubric_text=build_rubric_text()
    )
