# Callgrade

*Listen. Score. Improve.*

> **Project history:** this repository originally hosted a different
> capstone project, *Battery Stock Allocation & Delivery Optimization*.
> After a layoff I lost access to that project's data, and after joining a
> new employer I moved the capstone to this call-QA pipeline for a
> company's call center.

## Purpose

Callgrade downloads call recordings from the mCallCenter portal, samples a
subset, and grades each call with five methods so they can be compared
against grades from a person. Each call gets one level per KPI (for example
Poor, Satisfied, Excellent) instead of a points total. Calls are multilingual
(Sinhala, Tamil, English or a mix).

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
patchright install chrome
python -m src.main init
python -m src.main set-credentials     # portal username and password (stored in the OS keyring)
python -m src.main set-gemini-key      # Gemini API key (stored in the OS keyring)
python -m src.main check-config
```

## Knowledge base

The KPIs, level definitions and call guide live in a knowledge-base folder.

- `kb_sample/` is tracked in Git. Its content is invented and exists for
  tests and demos.
- `kb_private/` is gitignored. It holds the real guide. Select it with
  `[Knowledge] path = kb_private` in `settings.ini`, or per command with
  `--kb kb_private`.
- `01_KPIs/Scoring.md` must contain a `## Audio KPIs` table that maps KPI
  numbers to the signals B1 can measure:

```
## Audio KPIs

| No | Signal |
|---|---|
| 5 | talk_balance |
| 6 | silence |
| 9 | pace |
```

(The table above is an example. Use the KPI numbers from your own guide.)
Signals available: `talk_balance`, `silence`, `pace`.

## Methods

- **B1** - no-LLM baseline: audio features (talk ratio, silence, pace) mapped to levels for the audio KPIs only.
- **B2** - naive Gemini baseline: one call, no guide.
- **M1** - Gemini with the knowledge-base guide, one call per recording.
- **M2** - two Gemini calls: transcribe first, then grade the transcript.
- **M3** - M1 plus B1: the measured audio signals are given to Gemini together with the guide.

## Architecture

```mermaid
flowchart TD
    P[Portal: call log and recordings] --> F[Normalise and filter] --> S[Sample per agent] --> A[Audio preparation]
    K[Knowledge base: guide, scoring tables, agent types] --> Q[Prompt and answer schema]
    A --> B1[B1 audio rules, no LLM]
    A --> G[B2, M1, M2, M3 with Gemini]
    Q --> G
    G --> L[Request limiter and retries]
    L --> V[Validate levels, compute points in code]
    B1 --> V
    V --> R[Result files, JSONL]
    H[Human grades] --> E[Evaluate: accuracy, kappa, macro-F1, intervals]
    R --> E
```

## Commands, in run order

```
# 1. Fetch the call log, sample calls and download recordings (one browser session)
python -m src.main run-pipeline --seed 42

#    Or step by step: fetch-month, sample, fetch-recordings
python -m src.main fetch-month --from-date 2026-10-01 --to-date 2026-11-01
python -m src.main sample --seed 42
python -m src.main fetch-recordings

# 2. Score with each method (resumable; rerun to continue)
python -m src.main score --method B1 --kb kb_private
python -m src.main score --method B2 --kb kb_private
python -m src.main score --method M1 --kb kb_private
python -m src.main score --method M2 --kb kb_private
python -m src.main score --method M3 --kb kb_private
#    Options: --model, --run, --input, --limit
#    A result file made with another knowledge base is scored again
#    automatically; or delete the file, or use a new --run.

# 3. Write an empty grades sheet
python -m src.main write-gold-template --kb kb_private
#    Fill data/gold/grades.csv by hand. The grader must not have seen any AI output.
#    Or import a grading workbook (also writes the input CSV and copies the recordings):
#    python -m src.evaluation.import_sheet "Manual Grading/<file>.xlsx" --recordings "Manual Grading/Recordings"
#    Then score with --input data/samples/with_recordings_manual_grading.csv
#    Agent types (SM, IHM) come from kb_private/03_Company/Agent Types.md, keyed by the Agent column.

# 4. Compare every result file with the human grades
python -m src.main evaluate --kb kb_private
#    Optional: --second-grader other_grades.csv to measure human agreement

#    Before-and-after round on M2:
#    python -m src.evaluation.improvement_round compare --part test

# 5. Excel report for one result file
python -m src.main build-report --results data/results/<file>.jsonl --kb kb_private

# 6. Show the stages for a few calls (no Gemini needed with B1)
python -m src.main demo --calls 1 --kb kb_sample --methods B1
#    Writes data/results/*_rundemo.jsonl; evaluate ignores these by default.
```

Running `python -m src.main` with no arguments prints the list of commands.

## Audio preprocessing

| Consumer | Audio it receives |
|---|---|
| Gemini (B2, M1, M2, M3 upload) | The original recording as downloaded (8 kHz MP3 in the files checked). No resampling. |
| B1, M3 | 16 kHz mono 16-bit PCM WAV (M3 needs it for its audio features; it still sends the original recording to Gemini). Calls under 20 seconds are rejected, for M3 too. |

Upsampling 8 kHz audio to 16 kHz changes the format only. It adds no detail
above 4 kHz.

## Outputs

- `data/results/*.jsonl` - one line per call and method.
- `data/reports/evaluation/*.csv` - evaluation tables.
- `data/reports/report_*.xlsx` - per-result Excel report.

## Tests

```
.venv\Scripts\python.exe -m pytest -q
```

Tests use `kb_sample/` only and make no network calls.

## Known limits

- The portal's web application firewall blocks some logins.
- One request per call for B2, M1 and M3, two for M2. The built-in limiter assumes the free tier of
  `gemini-3.5-flash-lite` (15 a minute, 500 a day). On the free tier Google may use what you send to
  improve its products.
- Customer audio and the private guide are sent to Google when a Gemini method runs.
- AI grading can be wrong. Check it against human grades before trusting it.
- Upsampled 8 kHz audio has no detail above 4 kHz.
- The Git history contains the earlier points-based rubric.
