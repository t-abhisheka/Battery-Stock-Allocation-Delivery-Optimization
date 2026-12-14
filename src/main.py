"""CLI entry point for the Callgrade pipeline.

Stage 1 provides project setup and configuration only:
  python -m src.main init                 Create data directories and settings.ini
  python -m src.main set-credentials       Store portal username/password securely
  python -m src.main set-gemini-key        Store the Gemini API key securely
  python -m src.main check-config          Verify configuration is complete
"""
import argparse
import getpass
import shutil
import sys
import time as _time
from datetime import date
from pathlib import Path

import pandas as pd

from src import config
from src.logging_setup import setup_logging

logger = setup_logging()


def _previous_month_range(today: date | None = None) -> tuple[str, str]:
    """Returns (from_date, to_date) covering the full previous calendar month,
    as 'YYYY-MM-DD' strings with `to_date` exclusive (first day of the
    following month), matching the portal's observed range semantics."""
    today = today or date.today()
    first_of_this_month = today.replace(day=1)
    last_month_end = first_of_this_month
    last_month_start = (first_of_this_month.replace(day=1) - __import__("datetime").timedelta(days=1)).replace(day=1)
    return last_month_start.isoformat(), last_month_end.isoformat()


def _fresh_profile_dir(chrome_user_data_dir: str) -> str:
    """Resets the disposable working-copy Chrome profile from the pristine
    one and returns its path, or "" if no pristine profile is configured."""
    if not chrome_user_data_dir:
        return ""
    from src import webdriver_factory

    webdriver_factory.reset_working_profile(chrome_user_data_dir, config.CHROME_PROFILE_WORKING_DIR)
    return str(config.CHROME_PROFILE_WORKING_DIR)


def _resolve_latest_input(explicit: str | None, directory: Path, pattern: str) -> Path | None:
    """Returns the explicit path if given, otherwise the most recently
    modified file matching `pattern` in `directory`, or None if neither
    exists."""
    if explicit:
        return Path(explicit)
    candidates = sorted(directory.glob(pattern))
    return candidates[-1] if candidates else None


def _run_recordings_dir(from_date: str, to_date: str) -> Path:
    """Recordings for a given date range are kept in their own subfolder
    instead of dumping every run's files into one flat directory."""
    return config.RECORDINGS_DIR / f"{from_date}_to_{to_date}"


def _archive_csv(raw_csv_path: Path, archived_path: Path, retries: int = 5) -> None:
    """Moves the freshly-downloaded CSV to its archived name, overwriting
    any leftover file from a previous run, and tolerating Windows briefly
    still holding either file locked (Chrome just finished writing the
    source, or another program/handle still has the old destination open)."""
    last_error = None
    for i in range(retries):
        try:
            if archived_path.exists():
                archived_path.unlink()
            shutil.move(str(raw_csv_path), archived_path)
            return
        except PermissionError as e:
            last_error = e
            _time.sleep(1 + i)
    raise last_error


def cmd_dashboard(_args: argparse.Namespace) -> None:
    from src.cli_dashboard import run_dashboard

    run_dashboard()


def cmd_refresh_profile(_args: argparse.Namespace) -> None:
    """Copies cookies/session data from your real Chrome profile into the
    pristine automation profile, in one command instead of manual steps.

    This only automates the mechanical copy — it still requires that you
    actually browsed the portal for real first. There's no way to automate
    the trust itself; a real human browsing session is what Incapsula is
    checking for, and that can't be faked or skipped."""
    import os
    import subprocess

    def chrome_running() -> bool:
        try:
            out = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq chrome.exe"],
                capture_output=True, text=True, timeout=10,
            )
            return "chrome.exe" in out.stdout.lower()
        except Exception:
            return False

    if chrome_running():
        logger.error("Chrome is still running. Close all Chrome windows (check the tray too) and run this again.")
        sys.exit(1)

    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        logger.error("Could not resolve %LOCALAPPDATA%.")
        sys.exit(1)

    src = Path(local_app_data) / "Google" / "Chrome" / "User Data"
    dst = config.PROJECT_ROOT / "chrome_profile_pristine"
    src_cookies = src / "Default" / "Network" / "Cookies"
    if not src_cookies.exists():
        logger.error(f"Could not find Chrome's cookie file under {src}. Is Chrome installed/used under this account?")
        sys.exit(1)

    (dst / "Default" / "Network").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "Local State", dst / "Local State")
    shutil.copy2(src / "Default" / "Preferences", dst / "Default" / "Preferences")
    secure_prefs = src / "Default" / "Secure Preferences"
    if secure_prefs.exists():
        shutil.copy2(secure_prefs, dst / "Default" / "Secure Preferences")
    shutil.copy2(src_cookies, dst / "Default" / "Network" / "Cookies")

    local_storage_dst = dst / "Default" / "Local Storage"
    if local_storage_dst.exists():
        shutil.rmtree(local_storage_dst)
    shutil.copytree(src / "Default" / "Local Storage", local_storage_dst)

    settings = config.load_settings()
    settings["Portal"]["chrome_user_data_dir"] = str(dst)
    settings["Portal"]["chrome_profile_directory"] = "Default"
    config.save_settings(settings)

    logger.info(f"Profile refreshed from your real Chrome session -> {dst}")
    logger.info("You can now run fetch-month / run-pipeline / fetch-recordings.")


def cmd_init(_args: argparse.Namespace) -> None:
    config.ensure_directories()
    settings = config.load_settings()
    if not config.SETTINGS_FILE.exists():
        config.save_settings(settings)
    logger.info(f"Data directories ready under: {config.DATA_DIR}")
    logger.info(f"Settings file: {config.SETTINGS_FILE}")


def cmd_set_credentials(_args: argparse.Namespace) -> None:
    settings = config.load_settings()
    username = input("Portal username: ").strip()
    password = getpass.getpass("Portal password: ")

    settings["Portal"]["username"] = username
    config.save_settings(settings)
    config.set_portal_password(username, password)
    logger.info("Portal credentials saved (password stored in OS credential manager).")


def cmd_set_gemini_key(_args: argparse.Namespace) -> None:
    api_key = getpass.getpass("Gemini API key: ")
    config.set_gemini_api_key(api_key)
    logger.info("Gemini API key saved (stored in OS credential manager).")


def cmd_check_config(_args: argparse.Namespace) -> None:
    settings = config.load_settings()
    username = settings.get("Portal", "username", fallback="")
    password = config.get_portal_password(username) if username else None
    gemini_key = config.get_gemini_api_key()

    required_checks = {
        "Portal username set": bool(username),
        "Portal password stored": bool(password),
    }

    all_ok = True
    for label, ok in required_checks.items():
        logger.info(f"[{'OK' if ok else 'MISSING'}] {label}")
        all_ok = all_ok and ok

    if gemini_key:
        logger.info("[OK] Gemini API key stored")
    else:
        logger.info("[PENDING] Gemini API key not set (postponed — required before Stage 5).")

    if all_ok:
        logger.info("Configuration complete for login/scraping stages.")
    else:
        logger.warning("Configuration incomplete. Run set-credentials.")
        sys.exit(1)


def cmd_fetch_month(args: argparse.Namespace) -> None:
    import time as _time

    from patchright.sync_api import TimeoutError as PlaywrightTimeoutError

    from src import csv_loader, portal_scraper, webdriver_factory

    config.ensure_directories()
    settings = config.load_settings()
    username = settings.get("Portal", "username", fallback="")
    base_url = settings.get("Portal", "base_url", fallback="https://mcallcenter.mobitel.lk/")
    chrome_user_data_dir = settings.get("Portal", "chrome_user_data_dir", fallback="")
    chrome_profile_directory = settings.get("Portal", "chrome_profile_directory", fallback="Default")
    password = config.get_portal_password(username)

    if not username or not password:
        logger.error("Portal credentials are not set. Run set-credentials first.")
        sys.exit(1)

    from_date, to_date = (args.from_date, args.to_date) if args.from_date and args.to_date else _previous_month_range()
    logger.info(f"Fetching call log for range {from_date} .. {to_date} (end exclusive)")

    max_attempts = 10
    raw_csv_path = None
    for attempt in range(1, max_attempts + 1):
        browser = None
        try:
            browser = webdriver_factory.build_driver(
                config.RAW_CSV_DIR,
                headless=not args.show_browser,
                user_data_dir=_fresh_profile_dir(chrome_user_data_dir),
                profile_directory=chrome_profile_directory,
            )
            portal_scraper.login(browser.page, base_url, username, password)
            raw_csv_path = portal_scraper.download_monthly_csv(browser.page, config.RAW_CSV_DIR, from_date, to_date)
            break
        except portal_scraper.BotChallengeError as e:
            logger.warning(f"Attempt {attempt}/{max_attempts} blocked by portal WAF: {e}")
        except PlaywrightTimeoutError as e:
            logger.warning(f"Attempt {attempt}/{max_attempts} timed out (likely a WAF challenge): {e}")
        finally:
            if browser:
                browser.close()
        if attempt < max_attempts:
            _time.sleep(min(15 * attempt, 120))

    if raw_csv_path is None:
        logger.error(f"Giving up after {max_attempts} attempts — portal consistently blocked the session.")
        sys.exit(1)

    archived_path = config.RAW_CSV_DIR / f"call_log_{from_date}_to_{to_date}.csv"
    _archive_csv(raw_csv_path, archived_path)
    logger.info(f"Archived raw export to: {archived_path}")

    df = csv_loader.load_call_log_csv(archived_path)
    normalized_path = config.RAW_CSV_DIR / f"normalized_{from_date}_to_{to_date}.csv"
    df.to_csv(normalized_path, index=False)
    logger.info(f"Normalized {len(df)} records -> {normalized_path}")

    event_counts = df["Event"].value_counts().to_dict()
    logger.info(f"Event breakdown: {event_counts}")


def cmd_sample(args: argparse.Namespace) -> None:
    from src import sampling

    config.ensure_directories()
    settings = config.load_settings()
    min_duration_sec = settings.getint("Sampling", "min_duration_sec", fallback=20)
    target_total_sample = getattr(args, "target_total", None) or settings.getint("Sampling", "target_total_sample", fallback=1000)
    min_per_agent = getattr(args, "min_per_agent", None) or 0

    input_path = _resolve_latest_input(args.input, config.RAW_CSV_DIR, "normalized_*.csv")
    if input_path is None:
        logger.error("No normalized_*.csv found in data/raw_csv. Run fetch-month first, or pass --input.")
        sys.exit(1)

    logger.info(f"Loading: {input_path}")
    df = pd.read_csv(input_path)

    summary = sampling.population_summary(df, min_duration_sec=min_duration_sec)
    logger.info(
        f"Population: {summary['total_records']} total records, "
        f"{summary['eligible_records']} eligible (CALL_COMPLETED, >= {min_duration_sec}s), "
        f"{summary['unique_agents_eligible']} agents with eligible calls."
    )

    eligible = sampling.filter_eligible_calls(df, min_duration_sec=min_duration_sec)
    coverage = sampling.preview_agent_coverage(eligible, target_total_sample, min_per_agent=min_per_agent)
    if coverage["agents_excluded"] > 0:
        logger.warning(
            f"{coverage['agents_excluded']}/{coverage['agents_total']} agents would get zero calls at "
            f"target_total={target_total_sample}"
            + (f", min_per_agent={min_per_agent}" if min_per_agent else " (pass --min-per-agent 1 to guarantee coverage)")
            + "."
        )

    sampled = sampling.sample_calls_per_agent(
        eligible, target_total=target_total_sample, random_seed=args.seed, min_per_agent=min_per_agent
    )
    logger.info(f"Sampled {len(sampled)}/{target_total_sample} requested, across {sampled['Agent'].nunique()} agents.")

    output_path = config.SAMPLES_DIR / f"sampled_{input_path.stem}.csv"
    sampled.to_csv(output_path, index=False)
    logger.info(f"Saved sample -> {output_path}")


def cmd_fetch_recordings(args: argparse.Namespace) -> None:
    import time as _time

    from patchright.sync_api import TimeoutError as PlaywrightTimeoutError

    from src import http_client, webdriver_factory
    from src.portal_scraper import BotChallengeError, login

    config.ensure_directories()
    settings = config.load_settings()
    username = settings.get("Portal", "username", fallback="")
    base_url = settings.get("Portal", "base_url", fallback="https://mcallcenter.mobitel.lk/")
    chrome_user_data_dir = settings.get("Portal", "chrome_user_data_dir", fallback="")
    chrome_profile_directory = settings.get("Portal", "chrome_profile_directory", fallback="Default")
    recordings_max_workers = settings.getint("Recordings", "max_workers", fallback=5)
    password = config.get_portal_password(username)

    if not username or not password:
        logger.error("Portal credentials are not set. Run set-credentials first.")
        sys.exit(1)

    input_path = Path(args.input) if args.input else None
    if input_path is None:
        candidates = sorted(config.SAMPLES_DIR.glob("sampled_*.csv"))
        if not candidates:
            logger.error("No sampled_*.csv found in data/samples. Run `sample` first, or pass --input.")
            sys.exit(1)
        input_path = candidates[-1]

    logger.info(f"Loading sample: {input_path}")
    df = pd.read_csv(input_path, dtype={"Id": str})
    sampled_ids = df["Id"].astype(str).tolist()

    dates = pd.to_datetime(df["Date"])
    from_date = dates.min().strftime("%Y-%m-%d")
    to_date = (dates.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    logger.info(f"Fetching recordings for {len(sampled_ids)} sampled calls over {from_date} .. {to_date}")

    run_dir = _run_recordings_dir(from_date, to_date)
    max_attempts = 10
    found = {}
    for attempt in range(1, max_attempts + 1):
        browser = None
        try:
            browser = webdriver_factory.build_driver(
                run_dir,
                headless=not args.show_browser,
                user_data_dir=_fresh_profile_dir(chrome_user_data_dir),
                profile_directory=chrome_profile_directory,
            )
            login(browser.page, base_url, username, password)
            session = http_client.session_from_context(browser.context, browser.page)
            still_needed = [cid for cid in sampled_ids if cid not in found]
            fetched = http_client.fetch_recordings_for_sample_http(
                session, base_url, from_date, to_date, still_needed, run_dir, max_workers=recordings_max_workers
            )
            found.update({cid: f"{run_dir.name}/{filename}" for cid, filename in fetched.items()})
            break
        except (BotChallengeError, http_client.WAFBlockedError) as e:
            logger.warning(f"Attempt {attempt}/{max_attempts} blocked by portal WAF: {e}")
        except PlaywrightTimeoutError as e:
            logger.warning(f"Attempt {attempt}/{max_attempts} timed out (likely a WAF challenge): {e}")
        finally:
            if browser:
                browser.close()
        if attempt < max_attempts and len(found) < len(sampled_ids):
            _time.sleep(min(15 * attempt, 120))

    df["RecordingFile"] = df["Id"].astype(str).map(found)
    output_path = config.SAMPLES_DIR / f"with_recordings_{input_path.stem}.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Matched {len(found)}/{len(sampled_ids)} recordings. Saved -> {output_path}")


def cmd_run_pipeline(args: argparse.Namespace) -> None:
    """Stages 2-4 in one continuous browser session: a single login, a CSV
    export/download, then (still logged in, no second login) filtering,
    sampling, and paginating the table to fetch the sampled recordings."""
    import time as _time

    from patchright.sync_api import TimeoutError as PlaywrightTimeoutError

    from src import csv_loader, http_client, portal_scraper, sampling, webdriver_factory

    config.ensure_directories()
    settings = config.load_settings()
    username = settings.get("Portal", "username", fallback="")
    base_url = settings.get("Portal", "base_url", fallback="https://mcallcenter.mobitel.lk/")
    chrome_user_data_dir = settings.get("Portal", "chrome_user_data_dir", fallback="")
    chrome_profile_directory = settings.get("Portal", "chrome_profile_directory", fallback="Default")
    min_duration_sec = settings.getint("Sampling", "min_duration_sec", fallback=20)
    target_total_sample = getattr(args, "target_total", None) or settings.getint("Sampling", "target_total_sample", fallback=1000)
    min_per_agent = getattr(args, "min_per_agent", None) or 0
    sample_size_prompt = getattr(args, "sample_size_prompt", None)
    recordings_max_workers = settings.getint("Recordings", "max_workers", fallback=5)
    password = config.get_portal_password(username)

    if not username or not password:
        logger.error("Portal credentials are not set. Run set-credentials first.")
        sys.exit(1)

    from_date, to_date = (args.from_date, args.to_date) if args.from_date and args.to_date else _previous_month_range()
    sample_size_note = "sample size to be chosen after the CSV downloads" if sample_size_prompt else f"target sample size {target_total_sample}"
    logger.info(f"Running full pipeline for {from_date} .. {to_date} (end exclusive), {sample_size_note}")

    run_dir = _run_recordings_dir(from_date, to_date)
    max_attempts = 10
    sampled = None
    found = {}
    for attempt in range(1, max_attempts + 1):
        browser = None
        try:
            browser = webdriver_factory.build_driver(
                config.RAW_CSV_DIR,
                headless=not args.show_browser,
                user_data_dir=_fresh_profile_dir(chrome_user_data_dir),
                profile_directory=chrome_profile_directory,
            )
            portal_scraper.login(browser.page, base_url, username, password)

            if sampled is None:
                # Only done once: a retry after this point resumes with the
                # same sample instead of re-downloading/re-sampling the CSV.
                raw_csv_path = portal_scraper.download_monthly_csv(browser.page, config.RAW_CSV_DIR, from_date, to_date)
                archived_path = config.RAW_CSV_DIR / f"call_log_{from_date}_to_{to_date}.csv"
                _archive_csv(raw_csv_path, archived_path)
                df = csv_loader.load_call_log_csv(archived_path)
                normalized_path = config.RAW_CSV_DIR / f"normalized_{from_date}_to_{to_date}.csv"
                df.to_csv(normalized_path, index=False)
                logger.info(f"Normalized {len(df)} records -> {normalized_path}")

                if sample_size_prompt is not None:
                    target_total_sample, min_per_agent = sample_size_prompt(df, min_duration_sec)
                else:
                    eligible_preview = sampling.filter_eligible_calls(df, min_duration_sec=min_duration_sec)
                    coverage = sampling.preview_agent_coverage(eligible_preview, target_total_sample, min_per_agent=min_per_agent)
                    if coverage["agents_excluded"] > 0:
                        logger.warning(
                            f"{coverage['agents_excluded']}/{coverage['agents_total']} agents would get zero calls at "
                            f"target_total={target_total_sample}"
                            + (f", min_per_agent={min_per_agent}" if min_per_agent else " (pass --min-per-agent 1 to guarantee coverage)")
                            + "."
                        )

                eligible = sampling.filter_eligible_calls(df, min_duration_sec=min_duration_sec)
                sampled = sampling.sample_calls_per_agent(
                    eligible, target_total=target_total_sample, random_seed=args.seed, min_per_agent=min_per_agent
                )
                logger.info(f"Sampled {len(sampled)}/{target_total_sample} requested, across {sampled['Agent'].nunique()} agents.")

            session = http_client.session_from_context(browser.context, browser.page)
            still_needed = [cid for cid in sampled["Id"].astype(str) if cid not in found]
            fetched = http_client.fetch_recordings_for_sample_http(
                session, base_url, from_date, to_date, still_needed, run_dir, max_workers=recordings_max_workers
            )
            found.update({cid: f"{run_dir.name}/{filename}" for cid, filename in fetched.items()})
            break
        except (portal_scraper.BotChallengeError, http_client.WAFBlockedError) as e:
            logger.warning(f"Attempt {attempt}/{max_attempts} blocked by portal WAF: {e}")
        except PlaywrightTimeoutError as e:
            logger.warning(f"Attempt {attempt}/{max_attempts} timed out (likely a WAF challenge): {e}")
        finally:
            if browser:
                browser.close()
        if attempt < max_attempts:
            _time.sleep(min(15 * attempt, 120))

    if sampled is None:
        logger.error(f"Giving up after {max_attempts} attempts — portal consistently blocked the session.")
        sys.exit(1)

    sampled["RecordingFile"] = sampled["Id"].astype(str).map(found)
    output_path = config.SAMPLES_DIR / f"with_recordings_sampled_{from_date}_to_{to_date}.csv"
    sampled.to_csv(output_path, index=False)
    logger.info(f"Matched {len(found)}/{len(sampled)} recordings. Saved -> {output_path}")


def cmd_transcribe(args: argparse.Namespace) -> None:
    import concurrent.futures
    import json

    from src import gemini_client
    from src.pipeline import fallback, validation

    config.ensure_directories()
    settings = config.load_settings()
    model = settings.get("Gemini", "model", fallback="gemini-3.8-flash")
    max_retries = settings.getint("Gemini", "max_retries", fallback=4)
    file_processing_timeout_sec = settings.getint("Gemini", "file_processing_timeout_sec", fallback=120)

    input_path = Path(args.input) if args.input else None
    if input_path is None:
        candidates = sorted(config.SAMPLES_DIR.glob("with_recordings_*.csv"))
        if not candidates:
            logger.error("No with_recordings_*.csv found in data/samples. Run fetch-recordings/run-pipeline first.")
            sys.exit(1)
        input_path = candidates[-1]

    logger.info(f"Loading: {input_path}")
    df = pd.read_csv(input_path)
    rows = [
        (idx, row.get("Id", idx), row["RecordingFile"])
        for idx, row in df.iterrows() if pd.notna(row.get("RecordingFile"))
    ]
    logger.info(f"Evaluating {len(rows)} recordings via Gemini ({args.max_workers} concurrent)...")

    client = gemini_client.get_client()
    results: dict[int, dict] = {}
    error_log = fallback.ErrorLog()

    def _run(idx: int, call_id, filename: str) -> tuple[int, dict | None, tuple | None]:
        audio_path = config.RECORDINGS_DIR / filename
        if not audio_path.exists():
            logger.warning(f"Row {idx}: recording file not found: {audio_path}")
            return idx, None, (call_id, fallback.UnscoredReason.RECORDING_NOT_FOUND, str(audio_path))
        try:
            evaluation = gemini_client.evaluate_call(
                client, audio_path, model=model, max_retries=max_retries,
                file_processing_timeout_sec=file_processing_timeout_sec,
            )
            validated = validation.validate_call_evaluation(evaluation.model_dump())
            if not validated.ok:
                logger.warning(f"Row {idx} ({filename}): no usable score_breakdown in Gemini's response — marking unscored.")
                return idx, None, (call_id, fallback.UnscoredReason.LLM_RESPONSE_INVALID, "no usable score_breakdown")
            if validated.flags:
                logger.warning(f"Row {idx} ({filename}): validation corrected the response: {'; '.join(validated.flags)}")

            result = evaluation.model_dump()
            result["score_breakdown"] = validated.score_breakdown
            result["total_score"] = validated.total_score
            result["customer_tone"] = validated.customer_tone
            result["agent_tone"] = validated.agent_tone
            result["validation_flags"] = validated.flags
            return idx, result, None
        except Exception as e:
            logger.warning(f"Row {idx} ({filename}): Gemini evaluation failed: {e}")
            return idx, None, (call_id, fallback.UnscoredReason.LLM_CALL_FAILED, str(e))

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = [pool.submit(_run, idx, call_id, filename) for idx, call_id, filename in rows]
        for i, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            idx, result, failure = future.result()
            if result is not None:
                results[idx] = result
            if failure is not None:
                error_log.mark_unscored(*failure)
            if i % 10 == 0 or i == len(futures):
                logger.info(f"Evaluated {i}/{len(futures)} ({len(results)} succeeded so far)")

    if len(error_log) > 0:
        unscored_path = config.SAMPLES_DIR / f"unscored_{input_path.stem}.csv"
        pd.DataFrame(error_log.to_rows()).to_csv(unscored_path, index=False)
        logger.warning(f"{len(error_log)} unscored ({error_log.count_by_reason()}). Saved -> {unscored_path}")

    df["Transcript"] = df.index.map(lambda i: results.get(i, {}).get("transcript"))
    df["CustomerTone"] = df.index.map(lambda i: results.get(i, {}).get("customer_tone"))
    df["AgentTone"] = df.index.map(lambda i: results.get(i, {}).get("agent_tone"))
    df["TotalScore"] = df.index.map(lambda i: results.get(i, {}).get("total_score"))
    df["ScoreBreakdown"] = df.index.map(lambda i: json.dumps(results[i]["score_breakdown"]) if i in results else None)
    df["Notes"] = df.index.map(lambda i: results.get(i, {}).get("notes"))
    df["ValidationFlags"] = df.index.map(
        lambda i: "; ".join(results[i]["validation_flags"]) if i in results and results[i].get("validation_flags") else None
    )

    output_path = config.SAMPLES_DIR / f"evaluated_{input_path.stem}.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Evaluated {len(results)}/{len(rows)} recordings. Saved -> {output_path}")


def _resolve_scoring_input(explicit: str | None) -> Path:
    input_path = Path(explicit) if explicit else None
    if input_path is None:
        candidates = sorted(config.SAMPLES_DIR.glob("with_recordings_*.csv"))
        if not candidates:
            logger.error("No with_recordings_*.csv found in data/samples. Run fetch-recordings/run-pipeline first.")
            sys.exit(1)
        input_path = candidates[-1]
    return input_path


def cmd_score_naive(args: argparse.Namespace) -> None:
    """B2: naive LLM baseline — one Gemini call, no rubric breakdown.
    Exists only to produce comparison data for run_experiments.py."""
    from src import gemini_client
    from src.pipeline import fallback
    from src.rubric import MAX_TOTAL_SCORE

    config.ensure_directories()
    settings = config.load_settings()
    model = settings.get("Gemini", "model", fallback="gemini-3.8-flash")
    max_retries = settings.getint("Gemini", "max_retries", fallback=4)
    file_processing_timeout_sec = settings.getint("Gemini", "file_processing_timeout_sec", fallback=120)

    input_path = _resolve_scoring_input(args.input)
    logger.info(f"Loading: {input_path}")
    df = pd.read_csv(input_path)
    rows = [
        (idx, row.get("Id", idx), row["RecordingFile"])
        for idx, row in df.iterrows() if pd.notna(row.get("RecordingFile"))
    ]
    logger.info(f"Scoring {len(rows)} recordings with the naive (B2) LLM prompt...")

    client = gemini_client.get_client()
    results: dict[int, dict] = {}
    error_log = fallback.ErrorLog()

    for idx, call_id, filename in rows:
        audio_path = config.RECORDINGS_DIR / filename
        if not audio_path.exists():
            logger.warning(f"Row {idx}: recording file not found: {audio_path}")
            error_log.mark_unscored(call_id, fallback.UnscoredReason.RECORDING_NOT_FOUND, str(audio_path))
            continue
        try:
            evaluation = gemini_client.evaluate_call_naive(
                client, audio_path, model=model, max_retries=max_retries,
                file_processing_timeout_sec=file_processing_timeout_sec,
            )
            total_score = max(0, min(MAX_TOTAL_SCORE, round(evaluation.total_score)))
            results[idx] = {"NaiveTotalScore": total_score, "NaiveNotes": evaluation.notes}
        except Exception as e:
            logger.warning(f"Row {idx} ({filename}): Gemini evaluation failed: {e}")
            error_log.mark_unscored(call_id, fallback.UnscoredReason.LLM_CALL_FAILED, str(e))

    if len(error_log) > 0:
        unscored_path = config.SAMPLES_DIR / f"unscored_naive_{input_path.stem}.csv"
        pd.DataFrame(error_log.to_rows()).to_csv(unscored_path, index=False)
        logger.warning(f"{len(error_log)} unscored ({error_log.count_by_reason()}). Saved -> {unscored_path}")

    df["NaiveTotalScore"] = df.index.map(lambda i: results.get(i, {}).get("NaiveTotalScore"))
    df["NaiveNotes"] = df.index.map(lambda i: results.get(i, {}).get("NaiveNotes"))

    output_path = config.SAMPLES_DIR / f"naive_{input_path.stem}.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Naive-scored {len(results)}/{len(rows)} recordings. Saved -> {output_path}")


def cmd_score_transcribe_then_score(args: argparse.Namespace) -> None:
    """M2: transcribe-then-score ablation — two Gemini calls (transcribe,
    then score the transcript text alone). Exists only to produce
    comparison data for run_experiments.py."""
    import json

    from src import gemini_client
    from src.pipeline import fallback, validation

    config.ensure_directories()
    settings = config.load_settings()
    model = settings.get("Gemini", "model", fallback="gemini-3.8-flash")
    max_retries = settings.getint("Gemini", "max_retries", fallback=4)
    file_processing_timeout_sec = settings.getint("Gemini", "file_processing_timeout_sec", fallback=120)

    input_path = _resolve_scoring_input(args.input)
    logger.info(f"Loading: {input_path}")
    df = pd.read_csv(input_path)
    rows = [
        (idx, row.get("Id", idx), row["RecordingFile"])
        for idx, row in df.iterrows() if pd.notna(row.get("RecordingFile"))
    ]
    logger.info(f"Scoring {len(rows)} recordings with the transcribe-then-score (M2) method...")

    client = gemini_client.get_client()
    results: dict[int, dict] = {}
    error_log = fallback.ErrorLog()

    for idx, call_id, filename in rows:
        audio_path = config.RECORDINGS_DIR / filename
        if not audio_path.exists():
            logger.warning(f"Row {idx}: recording file not found: {audio_path}")
            error_log.mark_unscored(call_id, fallback.UnscoredReason.RECORDING_NOT_FOUND, str(audio_path))
            continue
        try:
            transcription, score = gemini_client.evaluate_call_transcribe_then_score(
                client, audio_path, model=model, max_retries=max_retries,
                file_processing_timeout_sec=file_processing_timeout_sec,
            )
            combined = {
                "transcript": transcription.transcript,
                "customer_tone": transcription.customer_tone,
                "agent_tone": transcription.agent_tone,
                "score_breakdown": score.score_breakdown.model_dump(),
                "total_score": score.total_score,
                "notes": score.notes,
            }
            validated = validation.validate_call_evaluation(combined)
            if not validated.ok:
                logger.warning(f"Row {idx} ({filename}): no usable score_breakdown — marking unscored.")
                error_log.mark_unscored(call_id, fallback.UnscoredReason.LLM_RESPONSE_INVALID, "no usable score_breakdown")
                continue
            if validated.flags:
                logger.warning(f"Row {idx} ({filename}): validation corrected the response: {'; '.join(validated.flags)}")

            results[idx] = {
                "M2Transcript": transcription.transcript,
                "M2CustomerTone": validated.customer_tone,
                "M2AgentTone": validated.agent_tone,
                "M2TotalScore": validated.total_score,
                "M2ScoreBreakdown": json.dumps(validated.score_breakdown),
                "M2Notes": score.notes,
            }
        except Exception as e:
            logger.warning(f"Row {idx} ({filename}): Gemini evaluation failed: {e}")
            error_log.mark_unscored(call_id, fallback.UnscoredReason.LLM_CALL_FAILED, str(e))

    if len(error_log) > 0:
        unscored_path = config.SAMPLES_DIR / f"unscored_m2_{input_path.stem}.csv"
        pd.DataFrame(error_log.to_rows()).to_csv(unscored_path, index=False)
        logger.warning(f"{len(error_log)} unscored ({error_log.count_by_reason()}). Saved -> {unscored_path}")

    for col in ("M2Transcript", "M2CustomerTone", "M2AgentTone", "M2TotalScore", "M2ScoreBreakdown", "M2Notes"):
        df[col] = df.index.map(lambda i, col=col: results.get(i, {}).get(col))

    output_path = config.SAMPLES_DIR / f"m2_{input_path.stem}.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"M2-scored {len(results)}/{len(rows)} recordings. Saved -> {output_path}")


def cmd_score_baseline(args: argparse.Namespace) -> None:
    """B1 baseline: score every recording with audio features + rule_scorer
    only (no LLM, no transcript). Normalized mono WAVs are cached under
    data/interim so a re-run doesn't re-decode recordings it already has."""
    import json

    from src import audio_prep
    from src.baseline import audio_features, rule_scorer
    from src.pipeline import fallback

    config.ensure_directories()
    settings = config.load_settings()
    min_duration_sec = settings.getint("Sampling", "min_duration_sec", fallback=20)

    input_path = Path(args.input) if args.input else None
    if input_path is None:
        candidates = sorted(config.SAMPLES_DIR.glob("with_recordings_*.csv")) + sorted(
            config.SAMPLES_DIR.glob("evaluated_*.csv")
        )
        if not candidates:
            logger.error("No with_recordings_*.csv or evaluated_*.csv found in data/samples. Run fetch-recordings/run-pipeline first.")
            sys.exit(1)
        input_path = max(candidates, key=lambda p: p.stat().st_mtime)

    logger.info(f"Loading: {input_path}")
    df = pd.read_csv(input_path)
    rows = [
        (idx, row.get("Id", idx), row["RecordingFile"])
        for idx, row in df.iterrows() if pd.notna(row.get("RecordingFile"))
    ]
    logger.info(f"Scoring {len(rows)} recordings with the B1 (no-LLM) baseline...")

    results: dict[int, dict] = {}
    error_log = fallback.ErrorLog()
    succeeded = 0
    for i, (idx, call_id, filename) in enumerate(rows, start=1):
        audio_path = config.RECORDINGS_DIR / filename
        if not audio_path.exists():
            logger.warning(f"Row {idx}: recording file not found: {audio_path}")
            error_log.mark_unscored(call_id, fallback.UnscoredReason.RECORDING_NOT_FOUND, str(audio_path))
            continue

        normalized_path = config.INTERIM_DIR / Path(filename).with_suffix(".wav")
        if not normalized_path.exists():
            prep_result = audio_prep.normalize_to_wav(audio_path, normalized_path, min_duration_sec=min_duration_sec)
            if not prep_result.ok:
                logger.warning(f"Row {idx} ({filename}): audio prep failed: {prep_result.error}")
                error_log.mark_unscored(call_id, fallback.UnscoredReason.AUDIO_PREP_FAILED, prep_result.error)
                continue

        features = audio_features.extract_features(normalized_path)
        scored = rule_scorer.score_call(features)
        results[idx] = {
            "BaselineTotalScore": scored.total_score,
            "BaselineScoreBreakdown": json.dumps(scored.score_breakdown),
            "BaselineNotes": scored.notes,
        }
        succeeded += 1
        if i % 25 == 0 or i == len(rows):
            logger.info(f"Baseline-scored {i}/{len(rows)} ({succeeded} succeeded so far)")

    df["BaselineTotalScore"] = df.index.map(lambda i: results.get(i, {}).get("BaselineTotalScore"))
    df["BaselineScoreBreakdown"] = df.index.map(lambda i: results.get(i, {}).get("BaselineScoreBreakdown"))
    df["BaselineNotes"] = df.index.map(lambda i: results.get(i, {}).get("BaselineNotes"))

    output_path = config.SAMPLES_DIR / f"baseline_{input_path.stem}.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Baseline-scored {succeeded}/{len(rows)} recordings. Saved -> {output_path}")

    if len(error_log) > 0:
        unscored_path = config.SAMPLES_DIR / f"unscored_baseline_{input_path.stem}.csv"
        pd.DataFrame(error_log.to_rows()).to_csv(unscored_path, index=False)
        logger.warning(f"{len(error_log)} unscored ({error_log.count_by_reason()}). Saved -> {unscored_path}")


def cmd_score_hybrid(args: argparse.Namespace) -> None:
    """M3: combine each call's already-computed LLM score (from `transcribe`)
    with its already-computed rule-based score (from `score-baseline`) —
    no re-decoding audio, no re-calling Gemini, just pipeline.hybrid_scorer
    on the two breakdowns that are already sitting in the CSV."""
    import json

    from src.baseline.rule_scorer import RuleScoreResult
    from src.pipeline import hybrid_scorer

    config.ensure_directories()
    settings = config.load_settings()
    rule_weight = getattr(args, "rule_weight", None)
    if rule_weight is None:
        rule_weight = settings.getfloat("Hybrid", "rule_weight", fallback=0.3)

    input_path = Path(args.input) if args.input else None
    if input_path is None:
        candidates = sorted(config.SAMPLES_DIR.glob("baseline_*.csv"))
        if not candidates:
            logger.error(
                "No baseline_*.csv found in data/samples. Run `transcribe` then `score-baseline` first "
                "(score-hybrid needs both the LLM and rule-based scores)."
            )
            sys.exit(1)
        input_path = candidates[-1]

    logger.info(f"Loading: {input_path}")
    df = pd.read_csv(input_path)
    for required_col in ("ScoreBreakdown", "BaselineScoreBreakdown"):
        if required_col not in df.columns:
            logger.error(f"'{required_col}' column not found in {input_path}. Need output from both `transcribe` and `score-baseline`.")
            sys.exit(1)

    results: dict[int, dict] = {}
    skipped = 0
    for idx, row in df.iterrows():
        if pd.isna(row.get("ScoreBreakdown")) or pd.isna(row.get("BaselineScoreBreakdown")):
            skipped += 1
            continue
        llm_breakdown = json.loads(row["ScoreBreakdown"])
        baseline_breakdown = json.loads(row["BaselineScoreBreakdown"])
        rule_result = RuleScoreResult(score_breakdown=baseline_breakdown, total_score=sum(baseline_breakdown.values()), notes="")

        try:
            hybrid = hybrid_scorer.combine(rule_result, llm_breakdown, rule_weight=rule_weight)
        except ValueError as e:
            logger.warning(f"Row {idx}: hybrid scoring failed: {e}")
            skipped += 1
            continue

        results[idx] = {
            "HybridTotalScore": hybrid.total_score,
            "HybridScoreBreakdown": json.dumps(hybrid.score_breakdown),
            "HybridNotes": hybrid.notes,
            "HybridDisagreements": "; ".join(hybrid.disagreements),
        }

    df["HybridTotalScore"] = df.index.map(lambda i: results.get(i, {}).get("HybridTotalScore"))
    df["HybridScoreBreakdown"] = df.index.map(lambda i: results.get(i, {}).get("HybridScoreBreakdown"))
    df["HybridNotes"] = df.index.map(lambda i: results.get(i, {}).get("HybridNotes"))
    df["HybridDisagreements"] = df.index.map(lambda i: results.get(i, {}).get("HybridDisagreements"))

    output_path = config.SAMPLES_DIR / f"hybrid_{input_path.stem}.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Hybrid-scored {len(results)}/{len(df)} rows ({skipped} skipped — missing LLM/baseline score). Saved -> {output_path}")


def cmd_build_report(args: argparse.Namespace) -> None:
    from src import report, results
    from src.scoring.knowledge import load_knowledge

    config.ensure_directories()
    path = Path(args.results)
    output = Path(args.output) if args.output else config.REPORTS_DIR / f"report_{path.stem}.xlsx"
    report.build_report(results.load(path), load_knowledge(config.knowledge_dir(args.kb)), output)
    print(f"report: {output}")


def cmd_demo(args: argparse.Namespace) -> None:
    """Show the scoring stages for the first few calls (resumable, files under run 'demo')."""
    from functools import partial

    from src import demo, gemini_client, results
    from src.evaluation import run_experiments
    from src.pipeline import run_scoring
    from src.scoring.knowledge import load_knowledge

    config.ensure_directories()
    settings = config.load_settings()
    k = load_knowledge(config.knowledge_dir(args.kb))
    input_path = Path(args.input) if args.input else None
    if input_path is None:
        candidates = sorted(config.SAMPLES_DIR.glob("with_recordings_*.csv"))
        if not candidates:
            logger.error("No with_recordings_*.csv found in data/samples.")
            sys.exit(1)
        input_path = max(candidates, key=lambda p: p.stat().st_mtime)
    rows = run_scoring.load_rows(input_path)[: args.calls]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    gemini_model = args.model or settings.get("Gemini", "model", fallback="gemini-3.8-flash")
    client = gemini_client.get_client() if any(m != "B1" for m in methods) else None
    scorers = {}
    for m in methods:
        model = "audio" if m == "B1" else gemini_model
        scorer = partial(run_scoring.score_one, method=m, k=k, client=client, model=model, run="demo", settings=settings)
        scorers[m] = (scorer, results.result_path(m, model, "demo"))
    gold_path = config.GOLD_DIR / "grades.csv"
    gold = run_experiments.load_gold(gold_path, k) if gold_path.exists() else None
    demo.run_demo(rows, k, scorers, gold)


def cmd_score(args: argparse.Namespace) -> None:
    """Score sampled calls with one method into a resumable JSONL file."""
    from functools import partial

    from src import gemini_client, results
    from src.pipeline import run_scoring
    from src.scoring.knowledge import load_knowledge

    config.ensure_directories()
    settings = config.load_settings()
    k = load_knowledge(config.knowledge_dir(args.kb))
    input_path = Path(args.input) if args.input else None
    if input_path is None:
        candidates = sorted(config.SAMPLES_DIR.glob("with_recordings_*.csv"))
        if not candidates:
            logger.error("No with_recordings_*.csv found in data/samples.")
            sys.exit(1)
        input_path = max(candidates, key=lambda p: p.stat().st_mtime)
    rows = run_scoring.load_rows(input_path)
    if args.limit:
        rows = rows[: args.limit]
    model = "audio" if args.method == "B1" else args.model or settings.get("Gemini", "model", fallback="gemini-3.8-flash")
    out_path = results.result_path(args.method, model, args.run)
    client = None if args.method == "B1" else gemini_client.get_client()
    scorer = partial(run_scoring.score_one, method=args.method, k=k, client=client, model=model, run=args.run, settings=settings)
    base = {"method": args.method, "model": model, "run": str(args.run), "kb_fingerprint": k.fingerprint}
    counts = run_scoring.score_calls(rows, args.method, out_path, scorer, base=base)
    print(f"scored={counts['scored']} skipped={counts['skipped']} failed={counts['failed']}")
    print(f"output: {out_path}")


def cmd_write_gold_template(args: argparse.Namespace) -> None:
    from src.evaluation import run_experiments
    from src.scoring.knowledge import load_knowledge

    path = Path(args.path) if args.path else config.GOLD_DIR / "grades.csv"
    if path.exists():
        logger.error(f"{path} already exists. It may hold human grades, so it is not overwritten.")
        sys.exit(1)
    run_experiments.write_gold_template(path, load_knowledge(config.knowledge_dir(args.kb)))
    print(f"template: {path}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from src.evaluation import run_experiments

    paths = [Path(p) for p in args.results] if args.results else sorted(config.RESULTS_DIR.glob("*.jsonl"))
    if not paths:
        logger.error("No result files found. Run `score` first.")
        sys.exit(1)
    gold = Path(args.gold) if args.gold else config.GOLD_DIR / "grades.csv"
    second = Path(args.second_grader) if args.second_grader else None
    tables = run_experiments.evaluate(args.kb, gold, paths, second)
    print(tables["summary"].to_string(index=False))
    print(f"tables: {config.REPORTS_DIR / 'evaluation'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="callgrade")
    subparsers = parser.add_subparsers(dest="command", required=False)

    subparsers.add_parser(
        "dashboard", help="Launch the interactive menu (same as running with no arguments)"
    ).set_defaults(func=cmd_dashboard)
    subparsers.add_parser("init", help="Create data directories and settings.ini").set_defaults(func=cmd_init)
    subparsers.add_parser("set-credentials", help="Store portal username/password securely").set_defaults(func=cmd_set_credentials)
    subparsers.add_parser("set-gemini-key", help="Store the Gemini API key securely").set_defaults(func=cmd_set_gemini_key)
    subparsers.add_parser("check-config", help="Verify configuration is complete").set_defaults(func=cmd_check_config)
    subparsers.add_parser(
        "refresh-profile", help="Copy cookies from your closed, real Chrome into the automation profile"
    ).set_defaults(func=cmd_refresh_profile)

    fetch_parser = subparsers.add_parser("fetch-month", help="Download and normalize a month's call log CSV")
    fetch_parser.add_argument("--from-date", dest="from_date", help="YYYY-MM-DD (default: 1st of previous month)")
    fetch_parser.add_argument("--to-date", dest="to_date", help="YYYY-MM-DD, exclusive (default: 1st of this month)")
    fetch_parser.add_argument("--show-browser", action="store_true", help="Run Chrome visibly instead of headless")
    fetch_parser.set_defaults(func=cmd_fetch_month)

    sample_parser = subparsers.add_parser("sample", help="Filter and randomly sample calls from a normalized CSV")
    sample_parser.add_argument("--input", help="Path to a normalized_*.csv (default: latest in data/raw_csv)")
    sample_parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible sampling")
    sample_parser.add_argument(
        "--target-total", dest="target_total", type=int, default=None,
        help="Total calls to sample across all agents (default: target_total_sample in settings.ini)",
    )
    sample_parser.add_argument(
        "--min-per-agent", dest="min_per_agent", type=int, default=None,
        help="Guarantee at least this many calls per agent, budget permitting (default: 0 / pure proportional)",
    )
    sample_parser.set_defaults(func=cmd_sample)

    rec_parser = subparsers.add_parser("fetch-recordings", help="Download recordings for a sampled-calls CSV")
    rec_parser.add_argument("--input", help="Path to a sampled_*.csv (default: latest in data/samples)")
    rec_parser.add_argument("--show-browser", action="store_true", help="Run Chrome visibly instead of headless")
    rec_parser.set_defaults(func=cmd_fetch_recordings)

    run_parser = subparsers.add_parser(
        "run-pipeline", help="Stages 2-4 in one browser session: fetch CSV, sample, fetch recordings"
    )
    run_parser.add_argument("--from-date", dest="from_date", help="YYYY-MM-DD (default: 1st of previous month)")
    run_parser.add_argument("--to-date", dest="to_date", help="YYYY-MM-DD, exclusive (default: 1st of this month)")
    run_parser.add_argument("--show-browser", action="store_true", help="Run Chrome visibly instead of headless")
    run_parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible sampling")
    run_parser.add_argument(
        "--target-total", dest="target_total", type=int, default=None,
        help="Total calls to sample across all agents (default: target_total_sample in settings.ini)",
    )
    run_parser.add_argument(
        "--min-per-agent", dest="min_per_agent", type=int, default=None,
        help="Guarantee at least this many calls per agent, budget permitting (default: 0 / pure proportional)",
    )
    run_parser.set_defaults(func=cmd_run_pipeline)

    transcribe_parser = subparsers.add_parser(
        "transcribe", help="Transcribe, tone-classify, and score recordings via Gemini"
    )
    transcribe_parser.add_argument("--input", help="Path to a with_recordings_*.csv (default: latest in data/samples)")
    transcribe_parser.add_argument("--max-workers", type=int, default=1, help="Concurrent Gemini requests (1 = sequential)")
    transcribe_parser.set_defaults(func=cmd_transcribe)

    naive_parser = subparsers.add_parser(
        "score-naive", help="B2: naive LLM baseline (one Gemini call, no rubric breakdown) — for method comparison only"
    )
    naive_parser.add_argument("--input", help="Path to a with_recordings_*.csv (default: latest in data/samples)")
    naive_parser.set_defaults(func=cmd_score_naive)

    m2_parser = subparsers.add_parser(
        "score-transcribe-then-score",
        help="M2: transcribe-then-score ablation (two Gemini calls) — for method comparison only",
    )
    m2_parser.add_argument("--input", help="Path to a with_recordings_*.csv (default: latest in data/samples)")
    m2_parser.set_defaults(func=cmd_score_transcribe_then_score)

    baseline_parser = subparsers.add_parser(
        "score-baseline", help="Score recordings with the B1 no-LLM baseline (audio features + rule_scorer)"
    )
    baseline_parser.add_argument(
        "--input", help="Path to a with_recordings_*.csv or evaluated_*.csv (default: latest in data/samples)"
    )
    baseline_parser.set_defaults(func=cmd_score_baseline)

    hybrid_parser = subparsers.add_parser(
        "score-hybrid", help="M3: combine already-computed LLM and rule-based scores per criterion"
    )
    hybrid_parser.add_argument("--input", help="Path to a baseline_*.csv (default: latest in data/samples)")
    hybrid_parser.add_argument(
        "--rule-weight", dest="rule_weight", type=float, default=None,
        help="Weight given to the rule-based score when blending (default: Hybrid.rule_weight in settings.ini)",
    )
    hybrid_parser.set_defaults(func=cmd_score_hybrid)

    score_parser = subparsers.add_parser("score", help="Score sampled calls with one method (resumable)")
    score_parser.add_argument("--method", required=True, choices=["B1", "B2", "M1", "M2", "M3"])
    score_parser.add_argument("--model", help="Gemini model (default: settings.ini)")
    score_parser.add_argument("--run", default="1")
    score_parser.add_argument("--input", help="Path to a with_recordings_*.csv (default: latest in data/samples)")
    score_parser.add_argument("--kb", help="Knowledge base folder (default: settings.ini)")
    score_parser.add_argument("--limit", type=int, help="Score only the first N calls")
    score_parser.set_defaults(func=cmd_score)

    gold_parser = subparsers.add_parser("write-gold-template", help="Write an empty human-grades CSV")
    gold_parser.add_argument("--kb", help="Knowledge base folder (default: settings.ini)")
    gold_parser.add_argument("--path", help="Output path (default: data/gold/grades.csv)")
    gold_parser.set_defaults(func=cmd_write_gold_template)

    eval_parser = subparsers.add_parser("evaluate", help="Compare result files with the human grades")
    eval_parser.add_argument("--kb", help="Knowledge base folder (default: settings.ini)")
    eval_parser.add_argument("--gold", help="Human grades CSV (default: data/gold/grades.csv)")
    eval_parser.add_argument("--results", nargs="+", help="Result .jsonl files (default: all in data/results)")
    eval_parser.add_argument("--second-grader", dest="second_grader", help="Second human's grades CSV")
    eval_parser.set_defaults(func=cmd_evaluate)

    report_parser = subparsers.add_parser("build-report", help="Build an Excel report from one result file")
    report_parser.add_argument("--results", required=True, help="Result .jsonl file")
    report_parser.add_argument("--kb", help="Knowledge base folder (default: settings.ini)")
    report_parser.add_argument("--output", help="Output .xlsx path (default: data/reports/report_<name>.xlsx)")
    report_parser.set_defaults(func=cmd_build_report)

    demo_parser = subparsers.add_parser("demo", help="Show the scoring stages for a few calls")
    demo_parser.add_argument("--calls", type=int, default=3)
    demo_parser.add_argument("--kb", help="Knowledge base folder (default: settings.ini)")
    demo_parser.add_argument("--input", help="Path to a with_recordings_*.csv (default: latest in data/samples)")
    demo_parser.add_argument("--methods", default="B1,B2,M1,M2,M3")
    demo_parser.add_argument("--model", help="Gemini model (default: settings.ini)")
    demo_parser.set_defaults(func=cmd_demo)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        cmd_dashboard(args)
        return
    args.func(args)


if __name__ == "__main__":
    main()
