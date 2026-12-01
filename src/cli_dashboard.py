"""Interactive menu for the Callgrade CLI.

Launched automatically when `python -m src.main` is run with no
subcommand (or via the explicit `dashboard` subcommand). Every action here
just builds an argparse.Namespace and calls the same cmd_* functions the
flag-based subcommands in main.py use, so behavior never diverges between
the two interfaces.
"""
import argparse
import concurrent.futures
import importlib
import tempfile
from pathlib import Path

import pyfiglet
import questionary
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src import config, usage_tracker

console = Console()

_STYLE = questionary.Style([
    ("qmark", "fg:#00afff bold"),
    ("question", "bold"),
    ("pointer", "fg:#00afff bold"),
    ("highlighted", "fg:#00afff bold"),
    ("selected", "fg:#00afff"),
])

REQUIRED_PACKAGES = {
    "patchright": "patchright",
    "pandas": "pandas",
    "numpy": "numpy",
    "xlsxwriter": "xlsxwriter",
    "keyring": "keyring",
    "google-genai": "google.genai",
    "requests": "requests",
    "beautifulsoup4": "bs4",
    "openpyxl": "openpyxl",
    "rich": "rich",
    "questionary": "questionary",
    "pyfiglet": "pyfiglet",
}


def _main_module():
    """Lazily imports src.main. Deferred (rather than a top-level import)
    because main.py imports this module from inside its own main()
    function, after main.py itself is already fully defined."""
    return importlib.import_module("src.main")


def _ns(**kwargs) -> argparse.Namespace:
    return argparse.Namespace(**kwargs)


def _ask_text(message: str, default: str = "") -> str:
    result = questionary.text(message, default=default, style=_STYLE).ask()
    return (result or "").strip()


def _ask_confirm(message: str, default: bool = False) -> bool:
    return bool(questionary.confirm(message, default=default, style=_STYLE).ask())


def _call_isolated(fn, *args, **kwargs):
    """Runs `fn` on a fresh thread and blocks for its result.

    questionary's .ask() calls asyncio.run() internally, which raises
    "asyncio.run() cannot be called from a running event loop" if called
    from a thread where one is already running — exactly the main thread,
    for as long as a Patchright/Playwright sync browser session is open
    there. asyncio event loops are thread-local, so a brand new thread has
    none set and asyncio.run() works fine there; this lets every prompt
    use the same questionary-based menu regardless of whether a browser
    session happens to be open."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(fn, *args, **kwargs).result()


def _ask_choice_questionary(message: str, options: list[str]) -> str:
    result = questionary.select(message, choices=options, style=_STYLE).ask()
    return result if result is not None else options[-1]


def _ask_text_safe(message: str, default: str = "") -> str:
    """Same prompt as _ask_text, safe to call while a Patchright/Playwright
    browser session is open in this thread (see _call_isolated)."""
    return _call_isolated(_ask_text, message, default)


def _ask_choice_safe(message: str, options: list[str]) -> str:
    """Same prompt as _ask_choice_questionary, safe to call while a
    Patchright/Playwright browser session is open in this thread (see
    _call_isolated)."""
    return _call_isolated(_ask_choice_questionary, message, options)


def _clear() -> None:
    console.clear()


def _pause() -> None:
    questionary.press_any_key_to_continue("Press any key to return to the menu...", style=_STYLE).ask()


def _run(fn, ns: argparse.Namespace) -> None:
    """Runs a cmd_* function, keeping the menu alive across the sys.exit()
    calls and exceptions those functions use to signal failure."""
    try:
        fn(ns)
    except SystemExit as e:
        if e.code not in (0, None):
            console.print(Panel("Exited with an error — see the log output above.", style="bold red", title="Failed"))
            _pause()
            return
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled.[/yellow]")
        return
    except Exception as e:
        console.print(Panel(str(e), style="bold red", title=f"Unexpected error: {type(e).__name__}"))
        _pause()
        return
    console.print(Panel("Done.", style="bold green"))
    _pause()


# ---------------------------------------------------------------------------
# Status: credentials & dependencies
# ---------------------------------------------------------------------------

def _check_packages() -> list[tuple[str, bool, str]]:
    rows = []
    for pip_name, module_name in REQUIRED_PACKAGES.items():
        try:
            importlib.import_module(module_name)
            rows.append((pip_name, True, ""))
        except ImportError as e:
            rows.append((pip_name, False, str(e)))
    return rows


def _check_browser() -> tuple[bool, str]:
    try:
        from src import webdriver_factory
        with tempfile.TemporaryDirectory() as tmp:
            browser = webdriver_factory.build_driver(Path(tmp), headless=True)
            browser.close()
        return True, "real Chrome launched via Patchright"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _check_keyring() -> tuple[bool, str]:
    try:
        import keyring
        return True, str(keyring.get_keyring())
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def show_status() -> None:
    _clear()
    _print_banner()
    settings = config.load_settings()
    username = settings.get("Portal", "username", fallback="")
    password = config.get_portal_password(username) if username else None
    gemini_key = config.get_gemini_api_key()
    chrome_user_data_dir = settings.get("Portal", "chrome_user_data_dir", fallback="")

    config_table = Table(title="Credentials & Config", header_style="bold cyan")
    config_table.add_column("Check")
    config_table.add_column("Status")
    config_table.add_column("Detail")

    def row(table: Table, label: str, ok: bool, detail: str = "") -> None:
        table.add_row(label, "[green]OK[/green]" if ok else "[red]MISSING[/red]", detail)

    row(config_table, "settings.ini exists", config.SETTINGS_FILE.exists(), str(config.SETTINGS_FILE))
    row(config_table, "Portal username set", bool(username), username)
    row(config_table, "Portal password stored", bool(password))
    row(config_table, "Gemini API key stored", bool(gemini_key))
    row(
        config_table,
        "Dedicated Chrome profile configured",
        bool(chrome_user_data_dir),
        chrome_user_data_dir or "(using a default, non-reset profile)",
    )
    console.print(config_table)

    deps_table = Table(title="Dependencies", header_style="bold cyan")
    deps_table.add_column("Package / Check")
    deps_table.add_column("Status")
    deps_table.add_column("Detail")
    for pip_name, ok, detail in _check_packages():
        row(deps_table, pip_name, ok, detail)

    browser_ok, browser_detail = _check_browser()
    row(deps_table, "Chrome (launched via Patchright)", browser_ok, browser_detail)

    keyring_ok, keyring_detail = _check_keyring()
    row(deps_table, "OS credential manager (keyring)", keyring_ok, keyring_detail)

    console.print(deps_table)
    _pause()


def show_usage() -> None:
    _clear()
    s = usage_tracker.summarize()
    table = Table(title="Gemini API Usage", header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Calls today", str(s.calls_today))
    table.add_row("  succeeded", str(s.successful_today))
    table.add_row("  failed", str(s.failed_today))
    table.add_row("Calls this month", str(s.calls_this_month))
    table.add_row("Calls all time", str(s.calls_all_time))
    table.add_row("Tokens all time", f"{s.total_tokens_all_time:,}")
    table.add_row("Estimated cost all time (USD)", f"${s.estimated_cost_usd_all_time:,.4f}")
    console.print(table)
    console.print("[dim]Cost figures are estimates derived from logged token counts, not a billing source of truth.[/dim]")
    _pause()


# ---------------------------------------------------------------------------
# Pipeline actions
# ---------------------------------------------------------------------------

def action_fetch_month() -> None:
    _clear()
    from_date = _ask_text("From date (YYYY-MM-DD, blank = previous month):")
    to_date = _ask_text("To date (YYYY-MM-DD, exclusive, blank = this month):")
    show_browser = _ask_confirm("Show the browser window instead of running headless?")
    ns = _ns(from_date=from_date or None, to_date=to_date or None, show_browser=show_browser)
    _run(_main_module().cmd_fetch_month, ns)


def _print_population_tables(summary: dict, title: str, min_duration_sec: int) -> None:
    table = Table(title=title, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Total records", str(summary["total_records"]))
    table.add_row(f"Eligible (CALL_COMPLETED, >= {min_duration_sec}s)", str(summary["eligible_records"]))
    table.add_row("Excluded (missed/too short)", str(summary["excluded_records"]))
    table.add_row("Agents with eligible calls", str(summary["unique_agents_eligible"]))
    table.add_row(
        "Eligible calls per agent (min / median / max)",
        f"{summary['calls_per_agent_min']} / {summary['calls_per_agent_median']:.0f} / {summary['calls_per_agent_max']}",
    )
    for label, count in summary["event_counts"].items():
        table.add_row(f"  Event: {label}", str(count))
    console.print(table)

    if summary["top_agents"]:
        top_table = Table(title="Top agents by eligible call count", header_style="bold cyan")
        top_table.add_column("Agent")
        top_table.add_column("Eligible calls", justify="right")
        for agent, count in summary["top_agents"]:
            top_table.add_row(str(agent), str(count))
        console.print(top_table)


def _resolve_sample_plan(eligible, default_target: int, ask_text, ask_choice, render_context) -> tuple[int, int]:
    """Interactively settles on (target_total, min_per_agent).

    Shows how many agents a chosen sample size would actually cover
    (proportional allocation rounds small agents down to zero once the
    target is small relative to the agent count) and lets the user
    increase the size or switch to guaranteeing at least 1 call per agent,
    instead of silently leaving some agents out of the sample.

    `ask_text`/`ask_choice` are swappable: a plain menu screen passes the
    direct questionary-based prompts, mid-pipeline (while a Patchright
    browser session is open) passes the _safe variants instead, which run
    the identical questionary UI on a separate thread (see _call_isolated).
    `render_context()` redraws the population tables; called at the top of
    every loop iteration (after a screen clear) so a round of "increase
    the size and try again" replaces the previous attempt instead of
    stacking under it."""
    from src import sampling

    min_per_agent = 0
    target_total = default_target

    while True:
        _clear()
        render_context()

        target_raw = ask_text("How many calls to sample in total, across all agents?", str(target_total))
        target_total = int(target_raw) if target_raw else target_total

        coverage = sampling.preview_agent_coverage(eligible, target_total, min_per_agent=min_per_agent)
        console.print(
            f"[dim]At {target_total} calls: {coverage['agents_covered']}/{coverage['agents_total']} agents "
            f"would get at least 1 call sampled ({coverage['agents_excluded']} would get none).[/dim]"
        )
        if coverage["agents_excluded"] == 0:
            return target_total, min_per_agent

        choice = ask_choice(
            f"{coverage['agents_excluded']} agent(s) would get zero calls at this size. What next?",
            [
                "Increase the sample size and re-check",
                "Guarantee at least 1 call per agent instead (may skew proportions)",
                "Proceed anyway",
            ],
        )
        if choice.startswith("Proceed"):
            return target_total, min_per_agent
        if choice.startswith("Guarantee"):
            min_per_agent = 1
            continue
        # "Increase": loop back and ask again, with the current value as the new default


def _prompt_sample_size(df, min_duration_sec: int) -> tuple[int, int]:
    """Callback handed to cmd_run_pipeline: called right after the call log
    CSV is downloaded and normalized, so the population can actually be
    shown before asking how many calls to sample — run-pipeline has no
    CSV to preview until that point. Returns (target_total, min_per_agent).

    Runs while the Patchright browser session is still open, so it uses the
    _safe prompt variants — same questionary menus as everywhere else, just
    run on a separate thread (see _call_isolated)."""
    from src import sampling

    settings = config.load_settings()
    default_target = settings.getint("Sampling", "target_total_sample", fallback=1000)
    summary = sampling.population_summary(df, min_duration_sec=min_duration_sec)

    def render_context() -> None:
        _print_population_tables(summary, "Population — just downloaded", min_duration_sec)

    eligible = sampling.filter_eligible_calls(df, min_duration_sec=min_duration_sec)
    return _resolve_sample_plan(eligible, default_target, _ask_text_safe, _ask_choice_safe, render_context)


def action_sample() -> None:
    _clear()
    import pandas as pd

    from src import sampling

    input_str = _ask_text("Input normalized_*.csv path (blank = latest in data/raw_csv):")
    input_path = _main_module()._resolve_latest_input(input_str or None, config.RAW_CSV_DIR, "normalized_*.csv")
    if input_path is None:
        console.print(Panel(
            "No normalized_*.csv found in data/raw_csv. Run 'Fetch month CSV only' first.",
            style="bold red", title="Nothing to sample",
        ))
        _pause()
        return

    settings = config.load_settings()
    min_duration_sec = settings.getint("Sampling", "min_duration_sec", fallback=20)
    default_target = settings.getint("Sampling", "target_total_sample", fallback=1000)

    df = pd.read_csv(input_path)
    summary = sampling.population_summary(df, min_duration_sec=min_duration_sec)

    def render_context() -> None:
        _print_population_tables(summary, f"Population — {input_path.name}", min_duration_sec)

    eligible = sampling.filter_eligible_calls(df, min_duration_sec=min_duration_sec)
    target_total, min_per_agent = _resolve_sample_plan(
        eligible, default_target, _ask_text, _ask_choice_questionary, render_context
    )
    _clear()
    render_context()
    seed_raw = _ask_text("Random seed (blank = random):")

    ns = _ns(
        input=str(input_path),
        seed=int(seed_raw) if seed_raw else None,
        target_total=target_total,
        min_per_agent=min_per_agent,
    )
    _run(_main_module().cmd_sample, ns)


def action_fetch_recordings() -> None:
    _clear()
    input_path = _ask_text("Input sampled_*.csv path (blank = latest in data/samples):")
    show_browser = _ask_confirm("Show the browser window instead of running headless?")
    ns = _ns(input=input_path or None, show_browser=show_browser)
    _run(_main_module().cmd_fetch_recordings, ns)


def action_run_pipeline() -> None:
    _clear()
    console.print(
        "[dim]The call log downloads first; you'll see its population and be asked "
        "how many calls to sample right after.[/dim]"
    )
    from_date = _ask_text("From date (YYYY-MM-DD, blank = previous month):")
    to_date = _ask_text("To date (YYYY-MM-DD, exclusive, blank = this month):")
    show_browser = _ask_confirm("Show the browser window instead of running headless?")
    seed_raw = _ask_text("Random seed (blank = random):")
    ns = _ns(
        from_date=from_date or None,
        to_date=to_date or None,
        show_browser=show_browser,
        seed=int(seed_raw) if seed_raw else None,
        target_total=None,
        sample_size_prompt=_prompt_sample_size,
    )
    _run(_main_module().cmd_run_pipeline, ns)


def action_transcribe() -> None:
    _clear()
    input_path = _ask_text("Input with_recordings_*.csv path (blank = latest in data/samples):")
    workers_raw = _ask_text("Concurrent Gemini requests:", default="1")
    ns = _ns(input=input_path or None, max_workers=int(workers_raw) if workers_raw else 1)
    _run(_main_module().cmd_transcribe, ns)


def action_score_naive() -> None:
    _clear()
    console.print("[dim]B2: one Gemini call, no rubric breakdown — a deliberately weak LLM baseline for comparison.[/dim]")
    input_path = _ask_text("Input with_recordings_*.csv path (blank = latest in data/samples):")
    ns = _ns(input=input_path or None)
    _run(_main_module().cmd_score_naive, ns)


def action_score_transcribe_then_score() -> None:
    _clear()
    console.print("[dim]M2: transcribe first, then score the transcript text alone (two Gemini calls).[/dim]")
    input_path = _ask_text("Input with_recordings_*.csv path (blank = latest in data/samples):")
    ns = _ns(input=input_path or None)
    _run(_main_module().cmd_score_transcribe_then_score, ns)


def action_score_baseline() -> None:
    _clear()
    console.print("[dim]No LLM, no transcript — scores every recording from audio features alone.[/dim]")
    input_path = _ask_text("Input with_recordings_*.csv or evaluated_*.csv path (blank = latest in data/samples):")
    ns = _ns(input=input_path or None)
    _run(_main_module().cmd_score_baseline, ns)


def action_score_hybrid() -> None:
    _clear()
    console.print("[dim]Combines the LLM score and the rule-based score already in baseline_*.csv — no re-run of either.[/dim]")
    input_path = _ask_text("Input baseline_*.csv path (blank = latest in data/samples):")
    weight_raw = _ask_text("Rule weight 0-1 (blank = settings.ini default):")
    ns = _ns(input=input_path or None, rule_weight=float(weight_raw) if weight_raw else None)
    _run(_main_module().cmd_score_hybrid, ns)


def action_build_report() -> None:
    _clear()
    input_path = _ask_text("Input evaluated_*.csv path (blank = latest in data/samples):")
    output_path = _ask_text("Output .xlsx path (blank = default):")
    ns = _ns(input=input_path or None, output=output_path or None)
    _run(_main_module().cmd_build_report, ns)


def action_setup_menu() -> None:
    m = _main_module()
    while True:
        _clear()
        _print_banner()
        console.rule("[bold cyan]Setup & credentials[/bold cyan]")
        choice = questionary.select(
            "Choose an action:",
            choices=[
                "Initialize project (create data dirs + settings.ini)",
                "Set portal credentials",
                "Set Gemini API key",
                "Refresh Chrome profile from your real browser session",
                questionary.Separator(),
                "Back",
            ],
            style=_STYLE,
        ).ask()
        if choice is None or choice == "Back":
            return
        if choice.startswith("Initialize"):
            _run(m.cmd_init, _ns())
        elif choice.startswith("Set portal"):
            _run(m.cmd_set_credentials, _ns())
        elif choice.startswith("Set Gemini"):
            _run(m.cmd_set_gemini_key, _ns())
        elif choice.startswith("Refresh"):
            _run(m.cmd_refresh_profile, _ns())


# ---------------------------------------------------------------------------
# Change variables
# ---------------------------------------------------------------------------

def _print_model_cost_comparison(comparison: dict) -> None:
    table = Table(
        title=f"Estimated cost for {comparison['num_calls']:,} calls, by model",
        header_style="bold cyan",
    )
    table.add_column("Model")
    table.add_column("Input $/1M tokens", justify="right")
    table.add_column("Output $/1M tokens", justify="right")
    table.add_column(f"Est. cost for {comparison['num_calls']:,} calls", justify="right")
    for row in comparison["rows"]:
        table.add_row(
            row["model"],
            f"${row['input_rate_per_million']:.2f}",
            f"${row['output_rate_per_million']:.2f}",
            f"${row['estimated_cost_for_n_calls']:,.2f}",
        )
    console.print(table)
    tpc = comparison["tokens_per_call"]
    console.print(
        f"[dim]Based on ~{tpc['prompt']:.0f} input / {tpc['output']:.0f} output tokens per call "
        f"({comparison['tokens_basis']}). Rates are from ai.google.dev as of 2026-11-24 and "
        f"change over time (gemini-3.8-flash rises on 2027-01-01) — re-check the live pricing "
        f"page and update PRICE_PER_MILLION_TOKENS_USD in src/usage_tracker.py periodically.[/dim]"
    )


def _action_auto_update_pricing(current_prices: dict) -> None:
    """Fetches current rates from ai.google.dev for every model already in
    `current_prices`, shows a before/after table, and only writes anything
    if the user confirms — scraping a live docs page is fragile enough
    that it should never silently overwrite a trusted rate."""
    from src import pricing_fetcher

    console.print("[dim]Fetching current pricing from ai.google.dev...[/dim]")
    try:
        found = pricing_fetcher.fetch_rates_for_models(list(current_prices.keys()))
    except Exception as e:
        console.print(Panel(f"Could not fetch pricing: {e}", style="bold red", title="Fetch failed"))
        _pause()
        return

    if not found:
        console.print(Panel(
            "Couldn't find pricing for any known model on the page — it may have changed "
            "structure. No changes made.", style="bold red", title="Nothing found",
        ))
        _pause()
        return

    diff_table = Table(title="Live pricing vs. current settings", header_style="bold cyan")
    diff_table.add_column("Model")
    diff_table.add_column("Current $/1M", justify="right")
    diff_table.add_column("Found on page $/1M", justify="right")
    diff_table.add_column("Change?")
    changed = {}
    for model, rates in current_prices.items():
        new_rates = found.get(model)
        current_str = f"${rates['input']:.2f}/${rates['output']:.2f}"
        if new_rates is None:
            diff_table.add_row(model, current_str, "—", "[dim]not found[/dim]")
            continue
        new_str = f"${new_rates['input']:.2f}/${new_rates['output']:.2f}"
        if new_rates["input"] == rates["input"] and new_rates["output"] == rates["output"]:
            diff_table.add_row(model, current_str, new_str, "[dim]same[/dim]")
        else:
            diff_table.add_row(model, current_str, new_str, "[yellow]CHANGED[/yellow]")
            changed[model] = new_rates
    console.print(diff_table)

    if not changed:
        console.print(Panel("Already up to date — no rates differ from the live page.", style="bold green"))
        _pause()
        return

    if _ask_confirm(f"Apply the {len(changed)} changed rate(s) above?"):
        for model, rates in changed.items():
            usage_tracker.set_price_override(model, rates["input"], rates["output"])
        console.print(Panel(f"Updated {len(changed)} model rate(s).", style="bold green"))
    else:
        console.print("[dim]No changes applied.[/dim]")
    _pause()


def action_update_gemini_pricing() -> None:
    """Lets the user correct or extend the $/token rates used for the
    Gemini model cost comparison, without touching src/usage_tracker.py.
    Overrides are stored in settings.ini and applied on top of the
    built-in rate table (usage_tracker.effective_prices())."""
    while True:
        _clear()
        _print_banner()
        console.rule("[bold cyan]Update Gemini API pricing[/bold cyan]")
        prices = usage_tracker.effective_prices()
        model_choices = [f"{m} — ${r['input']:.2f}/${r['output']:.2f} per 1M" for m, r in prices.items()]
        model_choices += [
            questionary.Separator(),
            "Auto-update all rates from ai.google.dev",
            "Add a new model",
            "Reset all overrides to built-in rates",
            "Back",
        ]
        choice = questionary.select("Which model's rate do you want to set?", choices=model_choices, style=_STYLE).ask()
        if choice is None or choice == "Back":
            return

        if choice == "Auto-update all rates from ai.google.dev":
            _action_auto_update_pricing(prices)
            continue

        if choice == "Reset all overrides to built-in rates":
            usage_tracker.reset_price_overrides()
            console.print(Panel("Pricing overrides cleared — back to built-in rates.", style="bold green"))
            _pause()
            continue

        if choice == "Add a new model":
            model = _ask_text("Model name (as used with the Gemini API):")
            if not model:
                continue
        else:
            model = choice.split(" — ")[0]

        input_raw = _ask_text(f"Input $ per 1M tokens for {model}:")
        output_raw = _ask_text(f"Output $ per 1M tokens for {model}:")
        try:
            input_rate = float(input_raw)
            output_rate = float(output_raw)
        except ValueError:
            console.print(Panel("Rates must be numbers, e.g. 0.75.", style="bold red"))
            _pause()
            continue

        usage_tracker.set_price_override(model, input_rate, output_rate)
        console.print(Panel(f"{model} set to ${input_rate:.2f}/${output_rate:.2f} per 1M tokens.", style="bold green"))
        _pause()


def action_change_variables() -> None:
    while True:
        _clear()
        _print_banner()
        console.rule("[bold cyan]Change variables[/bold cyan]")
        settings = config.load_settings()
        min_duration_sec = settings.get("Sampling", "min_duration_sec", fallback="20")
        model = settings.get("Gemini", "model", fallback="gemini-3.8-flash")
        max_retries = settings.get("Gemini", "max_retries", fallback="4")
        file_timeout = settings.get("Gemini", "file_processing_timeout_sec", fallback="120")
        recordings_workers = settings.get("Recordings", "max_workers", fallback="5")

        choice = questionary.select(
            "Which variable do you want to change?",
            choices=[
                f"Minimum call length counted as eligible (currently: {min_duration_sec}s)",
                f"Gemini model (currently: {model})",
                "Update Gemini API pricing rates",
                f"Recording download concurrency — max_workers (currently: {recordings_workers})",
                f"Gemini file-processing timeout — FILE_PROCESSING_TIMEOUT_SEC (currently: {file_timeout}s)",
                f"Gemini max retries (currently: {max_retries})",
                questionary.Separator(),
                "Back",
            ],
            style=_STYLE,
        ).ask()

        if choice is None or choice == "Back":
            return

        if choice.startswith("Minimum call length"):
            raw = _ask_text("New minimum call length (seconds):", min_duration_sec)
            if not raw.isdigit():
                console.print(Panel("Must be a whole number of seconds.", style="bold red"))
                _pause()
                continue
            settings["Sampling"]["min_duration_sec"] = raw
            config.save_settings(settings)
            console.print(Panel(f"min_duration_sec set to {raw}.", style="bold green"))
            _pause()

        elif choice.startswith("Gemini model"):
            comparison = usage_tracker.model_cost_comparison(1000)
            _print_model_cost_comparison(comparison)
            model_choices = []
            for row in comparison["rows"]:
                label = f"{row['model']} — ${row['input_rate_per_million']:.2f}/${row['output_rate_per_million']:.2f} per 1M"
                if row["model"] == model:
                    label += " (current)"
                model_choices.append(label)
            model_choices += [questionary.Separator(), "Other (type a custom model name)"]
            selection = questionary.select("Choose a Gemini model:", choices=model_choices, style=_STYLE).ask()
            if selection is None:
                continue
            if selection.startswith("Other"):
                new_model = _ask_text("Custom model name:", model)
                if not new_model:
                    continue
            else:
                new_model = selection.split(" — ")[0]
            settings["Gemini"]["model"] = new_model
            config.save_settings(settings)
            console.print(Panel(f"Gemini model set to {new_model}.", style="bold green"))
            _pause()

        elif choice.startswith("Update Gemini API pricing"):
            action_update_gemini_pricing()

        elif choice.startswith("Recording download concurrency"):
            raw = _ask_text("New max_workers (concurrent recording downloads):", recordings_workers)
            if not raw.isdigit() or int(raw) < 1:
                console.print(Panel("Must be a whole number >= 1.", style="bold red"))
                _pause()
                continue
            if "Recordings" not in settings:
                settings["Recordings"] = {}
            settings["Recordings"]["max_workers"] = raw
            config.save_settings(settings)
            console.print(Panel(f"Recordings max_workers set to {raw}.", style="bold green"))
            _pause()

        elif choice.startswith("Gemini file-processing timeout"):
            raw = _ask_text("New file-processing timeout (seconds):", file_timeout)
            if not raw.isdigit() or int(raw) < 1:
                console.print(Panel("Must be a whole number >= 1.", style="bold red"))
                _pause()
                continue
            settings["Gemini"]["file_processing_timeout_sec"] = raw
            config.save_settings(settings)
            console.print(Panel(f"Gemini file-processing timeout set to {raw}s.", style="bold green"))
            _pause()

        elif choice.startswith("Gemini max retries"):
            raw = _ask_text("New max retries on a transient Gemini error:", max_retries)
            if not raw.isdigit() or int(raw) < 0:
                console.print(Panel("Must be a whole number >= 0.", style="bold red"))
                _pause()
                continue
            settings["Gemini"]["max_retries"] = raw
            config.save_settings(settings)
            console.print(Panel(f"Gemini max_retries set to {raw}.", style="bold green"))
            _pause()


# ---------------------------------------------------------------------------
# Run pipeline - Manual (submenu)
# ---------------------------------------------------------------------------

def action_run_pipeline_manual_menu() -> None:
    while True:
        _clear()
        console.rule("[bold cyan]Run pipeline - Manual[/bold cyan]")
        choice = questionary.select(
            "Choose a stage:",
            choices=[
                "Fetch month CSV only",
                "Sample only",
                "Fetch recordings only",
                "Transcribe recordings (Gemini)",
                "Score baseline (no LLM)",
                "Score hybrid (M3)",
                "Score naive LLM (B2, comparison only)",
                "Score transcribe-then-score (M2, comparison only)",
                "Build Excel report",
                questionary.Separator(),
                "Back",
            ],
            style=_STYLE,
        ).ask()
        if choice is None or choice == "Back":
            return
        if choice.startswith("Fetch month"):
            action_fetch_month()
        elif choice.startswith("Sample only"):
            action_sample()
        elif choice.startswith("Fetch recordings"):
            action_fetch_recordings()
        elif choice.startswith("Transcribe"):
            action_transcribe()
        elif choice.startswith("Score baseline"):
            action_score_baseline()
        elif choice.startswith("Score hybrid"):
            action_score_hybrid()
        elif choice.startswith("Score naive"):
            action_score_naive()
        elif choice.startswith("Score transcribe-then-score"):
            action_score_transcribe_then_score()
        elif choice.startswith("Build Excel"):
            action_build_report()


# ---------------------------------------------------------------------------
# Settings (submenu)
# ---------------------------------------------------------------------------

def action_settings_menu() -> None:
    while True:
        _clear()
        _print_banner()
        console.rule("[bold cyan]Settings[/bold cyan]")
        choice = questionary.select(
            "Choose an option:",
            choices=[
                "Setup & credentials",
                "Change variables",
                "Check status (credentials & dependencies)",
                questionary.Separator(),
                "Back",
            ],
            style=_STYLE,
        ).ask()
        if choice is None or choice == "Back":
            return
        if choice.startswith("Setup"):
            action_setup_menu()
        elif choice.startswith("Change variables"):
            action_change_variables()
        elif choice.startswith("Check status"):
            show_status()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _print_banner() -> None:
    banner = pyfiglet.figlet_format("CALLGRADE", font="ansi_shadow")
    console.print(f"[bold yellow]{banner}[/bold yellow]", end="")
    console.print("[dim]Listen. Score. Improve.[/dim]\n")


def run_dashboard() -> None:
    config.ensure_directories()
    while True:
        _clear()
        _print_banner()
        choice = questionary.select(
            "What would you like to do?",
            choices=[
                "Run pipeline - Auto",
                "Run pipeline - Manual",
                "View Gemini API usage",
                "Settings",
                questionary.Separator(),
                "Exit",
            ],
            style=_STYLE,
        ).ask()

        if choice is None or choice == "Exit":
            console.print("[dim]Goodbye.[/dim]")
            return
        if choice == "Run pipeline - Auto":
            action_run_pipeline()
        elif choice == "Run pipeline - Manual":
            action_run_pipeline_manual_menu()
        elif choice.startswith("View Gemini"):
            show_usage()
        elif choice == "Settings":
            action_settings_menu()
