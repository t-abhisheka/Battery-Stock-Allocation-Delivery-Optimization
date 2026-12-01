# Callgrade

*Listen. Score. Improve.*

> **Note on project history:** this repository originally hosted a
> different capstone project, *Battery Stock Allocation & Delivery
> Optimization*, built around a battery retailer's ERP data. Following a
> layoff from that company, I no longer have access to its data or
> systems, so that project could not be completed. After joining
> Homelands Group, I started this new project — a call-recording QA
> scoring pipeline for their call center — and am continuing my capstone
> work on it instead. The git history below reflects this new project
> only.

Scrapes call recordings from the mCallCenter portal, samples a subset for QA,
and scores them against Homelands Group's sales-call rubric (11 criteria,
multilingual — Sinhala, Tamil, English, or a mix), producing a final Excel
report. Calls are scored three ways so the methods can be compared against
each other and against a human-rated gold set:

- **B1 — audio baseline (no LLM).** Rule-based scoring from audio features
  alone (talk ratio, silence, pacing) — the non-LLM reference point.
- **M1 — Gemini LLM.** Full rubric prompt against the recording, returning a
  structured per-criterion breakdown, tones, and total score.
- **M3 — hybrid.** Blends B1 and M1 per criterion (LLM-weighted, with the
  rule-based score as an independent cross-check) and flags criteria where
  the two disagree.

Every LLM response is validated against the rubric before use (missing/
out-of-range scores are corrected and flagged, totals are always recomputed
rather than trusted), and every call that can't be scored — too short,
recording missing, Gemini retries exhausted — gets a logged reason instead
of silently disappearing from the data.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe -m src.main init               # create data/ dirs and settings.ini
.\.venv\Scripts\python.exe -m src.main set-credentials     # portal username/password (stored in Windows Credential Manager)
.\.venv\Scripts\python.exe -m src.main set-gemini-key       # Gemini API key (same secure storage)
.\.venv\Scripts\python.exe -m src.main check-config         # verify everything above is set
```

Browser automation uses [Patchright](https://github.com/Kaliiiiiiiiii-Vinyzu/patchright-python),
a patched Playwright build, driving real installed Chrome rather than a
bundled Chromium. Install the browser once after `pip install`:

```powershell
.\.venv\Scripts\python.exe -m patchright install chrome
```

## Interactive menu

The easiest way to drive everything — setup, credential/dependency checks,
every pipeline stage, and Gemini API usage — is the interactive menu:

```powershell
.\.venv\Scripts\python.exe -m src.main
```

(running with no arguments, or `... -m src.main dashboard`, launches it).
The menu is laid out as:

```
Run pipeline - Auto
Run pipeline - Manual
    Fetch month CSV only
    Sample only
    Fetch recordings only
    Transcribe recordings (Gemini)
    Build Excel report
View Gemini API usage
Settings
    Setup & credentials
    Change variables
    Check status (credentials & dependencies)
---------------
Exit
```

- **Run pipeline - Auto** — fetch CSV, sample, and fetch recordings in one
  continuous browser session. Shows the actual population (total records,
  how many are eligible, agent counts and spread) right after the CSV
  downloads — the earliest point it can — before asking how many calls you
  want sampled in total (default: `target_total_sample` in `settings.ini`).
  After you pick a number, it also checks how many agents that size would
  actually cover — proportional sampling rounds low-volume agents down to
  zero once the target gets small relative to the agent count — and if
  some would be left out, lets you increase the size, guarantee at least
  one call per agent instead (`--min-per-agent`, skews proportions toward
  small agents), or proceed anyway
- **Run pipeline - Manual** — the same stages run one at a time
  (fetch/sample/fetch-recordings/transcribe/build-report); **Sample only**
  gets the same population-preview + coverage-check treatment as above
- **View Gemini API usage** — calls made today/this month/all time, tokens
  used, and a rough cost estimate
- **Settings** — **Setup & credentials** (init, portal credentials, Gemini
  key, refresh the Chrome profile), **Change variables** (edit
  `min_duration_sec`, the Gemini model — picked from a dropdown of the 10
  models this app can actually use, with a cost-for-1000-calls comparison
  shown first; see caveat below — recording-download concurrency, Gemini's
  file-processing timeout, retry count, and an **Update Gemini API
  pricing** screen to correct or add $/token rates without touching
  source code; all saved to `settings.ini` immediately), and **Check
  status** (are credentials stored, are all dependencies — packages,
  Chrome via Patchright, the OS keyring backend — actually working, not
  just installed)

It's a thin wrapper: every menu action calls the exact same code as the
flag-based subcommands below, so the two are always in sync.

## Running the pipeline (flags, for scripting)

The simplest path, one browser login covering CSV export, sampling, and
recording downloads:

```powershell
.\.venv\Scripts\python.exe -m src.main run-pipeline --show-browser --seed 42
```

- `--from-date` / `--to-date`: `YYYY-MM-DD`, `--to-date` exclusive (default: the
  previous full calendar month)
- `--show-browser`: show Chrome instead of running headless (useful while
  diagnosing a block — see below)
- `--seed`: fixes the random sample for reproducibility

Then transcribe/score the sampled recordings (M1), add the audio baseline
and hybrid blend (B1/M3), and build the report:

```powershell
.\.venv\Scripts\python.exe -m src.main transcribe --max-workers 5
.\.venv\Scripts\python.exe -m src.main score-baseline
.\.venv\Scripts\python.exe -m src.main score-hybrid
.\.venv\Scripts\python.exe -m src.main build-report
```

Each command defaults to the latest matching file in `data/samples/`, or pass
`--input` explicitly. Individual stages (`fetch-month`, `sample`,
`fetch-recordings`) are also available if you want to run/debug one piece at
a time — see `--help` on each subcommand.

Two more subcommands exist only for the method comparison, not the real
pipeline: `score-naive` (B2 — one Gemini call, no rubric breakdown) and
`score-transcribe-then-score` (M2 — transcribe and score as two separate
Gemini calls). Once a hybrid-scored CSV (and optionally these two) exist,
compare every method against a human-rated gold set:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.run_experiments --gold data/gold/gold_scores.csv
```

This reports MAE, Spearman rank correlation, weighted Cohen's kappa, and
tone accuracy/macro-F1 for each method (B1/M1/M3, and B2/M2 if present).
`--write-gold-template` writes an empty gold CSV with the right headers to
fill in by hand.

## Project layout

- `src/config.py` — settings (`settings.ini`, gitignored) and secure
  credential storage via `keyring`
- `src/webdriver_factory.py` — launches real Chrome via Patchright with a
  persistent profile
- `src/portal_scraper.py` — Patchright login + CSV export
- `src/csv_loader.py` — normalizes the raw portal CSV
- `src/sampling.py` — eligibility filter + **placeholder** per-agent random
  sampling (swap in the real business rule here when defined)
- `src/http_client.py` — paginates the call log table and downloads
  recordings via plain HTTP (reusing the browser session's cookies), not a
  second browser session
- `src/audio_prep.py` — normalizes a downloaded recording into mono 16kHz
  PCM WAV (via PyAV, no system ffmpeg needed) for the baseline and Gemini
- `src/rubric.py` — the actual Homelands QA rubric (11 criteria, max 39),
  multilingual (Sinhala/Tamil/English/mix)
- `src/prompts.py` — Gemini prompt variants: M1 (full rubric, used by the
  real pipeline), plus B2/M2 (comparison-only ablations)
- `src/gemini_client.py` — uploads each recording to Gemini (M1 prompt),
  returns a structured transcript/tones/score
- `src/baseline/audio_features.py` — B1's audio-only feature extraction
  (VAD, turn segmentation, talk ratio/silence/pacing) — no ASR, no LLM
- `src/baseline/rule_scorer.py` — B1: turns those features into a rubric
  score with no transcript (criteria about call content score 0 by design)
- `src/pipeline/hybrid_scorer.py` — M3: blends B1 and M1 per criterion,
  flags disagreements, always recomputes the total
- `src/pipeline/validation.py` — validates a parsed Gemini evaluation
  against the rubric (clamps/flags out-of-range or missing scores, never
  trusts a reported total)
- `src/pipeline/fallback.py` — structured unscored-call records so a call
  that fails to score is logged with a reason, not dropped
- `src/evaluation/metrics.py` — MAE, Spearman, weighted Cohen's kappa, and
  tone accuracy/macro-F1 against the human gold set
- `src/evaluation/run_experiments.py` — runs every implemented method
  against the gold set and prints a side-by-side comparison table
- `src/report.py` — builds the final `.xlsx` (Call Details, Summary, By
  Agent sheets)
- `src/usage_tracker.py` — logs every Gemini call locally (tokens,
  success/failure) for the usage dashboard; holds the Gemini pricing table
- `src/pricing_fetcher.py` — scrapes current rates from ai.google.dev for
  the "Auto-update pricing" screen
- `src/cli_dashboard.py` — the interactive menu (`rich` + `questionary`)
- `src/main.py` — the CLI wiring all of the above together

## Known limitations

**The portal's WAF (Incapsula) blocks some login attempts unpredictably.**
This is a per-attempt probability tied to the automated browser session
itself (manual logins from the same network are never challenged), not
something that accumulates or that retrying rapidly fixes. Browser
automation runs through Patchright (a stealth-patched Playwright build that
reduces automation fingerprints), but we still don't attempt to solve or
bypass a challenge once the WAF serves one — `run-pipeline`/`fetch-month`/
`fetch-recordings` make a small number of independent attempts with a short
pause, and if all of them are blocked, the browser is left open for ~60s so
you can see what happened before the command exits. If it's been stale for
a while, run:

```powershell
.\.venv\Scripts\python.exe -m src.main refresh-profile
```

after browsing the portal for a minute in your normal Chrome and closing it
— this copies your real session's cookies into the automation profile. It
only automates the mechanical copy step; a real human browsing session is
what actually earns the WAF's trust, and that can't be scripted around.

**Gemini's free tier caps out fast.** 20 requests/day on `gemini-3.8-flash`
is enough for a quick test, not for processing hundreds of calls. Moving to
a paid tier is a hard requirement for real volume, not just a speed
optimization (cost at ~1,000 calls/month is roughly $10–30/month depending
on the model — see pricing at ai.google.dev). The interactive menu's
**View Gemini API usage** screen tracks real call counts, tokens, and a
rough running cost estimate, so you don't have to guess.

**The per-model $/token rates in `src/usage_tracker.py` were pulled from
ai.google.dev on 2026-11-24 and will go stale.** The **Change variables →
Gemini model** screen (a dropdown, not free text) lists the 10 Gemini
models this app can actually use — ones that accept audio input and
support structured JSON output: `gemini-3.8-flash` (default),
`gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-pro-preview`,
`gemini-3.1-flash-lite`, `gemini-3-flash-preview`, `gemini-4-carbon`,
`gemini-4-argon`, `gemini-4-neon`, `gemini-4-hydrogen`. Image-generation
("Nano Banana"), text-to-speech, Live/realtime, the dedicated
transcription model, embeddings, and robotics models are deliberately
left out — they can't do what this app needs. The cost-for-1000-calls
comparison combines your machine's *real* measured tokens-per-call (once
you have successful calls logged) with those rates. Two scheduled
increases to watch: `gemini-3.8-flash`/`gemini-3.6-flash` rise from
$0.75/$3.75 to $1.50/$7.50 on 2027-01-01, and `gemini-4-carbon`/
`gemini-4-argon` rise from $2.00/$10.00 to $4.00/$20.00 on 2026-12-01.
**Change variables → Update Gemini API pricing** lets you correct a rate
or add a new model's rate without touching source code — it's stored in
`settings.ini`, not hardcoded. Its **Auto-update all rates from
ai.google.dev** option (`src/pricing_fetcher.py`) scrapes the live pricing
page for all 10 models and shows a before/after table; nothing is saved
until you confirm. It prefers each model's audio-input rate where one is
listed separately (every call here uploads a recording), and leaves a
model out of the comparison entirely — rather than guessing — if its
section of the page can't be confidently parsed. Still worth spot-checking
occasionally: it's reading a page meant for humans, not an API.

**The sampling rule is a placeholder.** `sampling.sample_calls_per_agent`
currently does proportional-by-agent random sampling. Replace it with the
real business rule once defined; nothing else in the pipeline depends on how
it picks rows.

**Customer call audio is sent to Google (Gemini) for transcription.**
Confirm this is acceptable under your company's data-handling policy before
running this at real scale — these are real customer voice recordings, not
synthetic test data.

**Still needed, not yet done:** a human-scored gold set large enough for a
formal method comparison (today's comparison runs on a handful of calls),
EDA notebooks, the A1 (cheap vs. strong model) and A2 (repeat-run
consistency) ablations, and written reproducibility/data-privacy docs.
