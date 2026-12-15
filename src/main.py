"""CLI entry point for the Callgrade pipeline.

Run `python -m src.main` with no arguments to list every subcommand.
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


def default_result_files() -> list[Path]:
    """All result files except demo runs, which hold only a few calls."""
    return sorted(p for p in config.RESULTS_DIR.glob("*.jsonl") if not p.stem.endswith("_rundemo"))


def cmd_evaluate(args: argparse.Namespace) -> None:
    from src.evaluation import run_experiments

    paths = [Path(p) for p in args.results] if args.results else default_result_files()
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
        parser.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
