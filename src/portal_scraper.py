"""Patchright (Playwright) automation against the mcallcenter.mobitel.lk
portal.

Field IDs / classes below were confirmed against the saved reference pages
in ai_resources/ (login page, table-loaded page) and the captured HAR file:
  - Login form: #Username, #Password, #login
  - Call Log nav link: <a>Call Log</a>
  - Call log table filters: #from, #to, .search-form-btn, .export-form-btn
  - Exported file name: MMCC_Calllog.csv
"""
import logging
import time
from pathlib import Path

from patchright.sync_api import Page, TimeoutError as PlaywrightTimeoutError

# Queue dropdown value for "INCOMING" (all incoming queues) — confirmed from
# the saved table page's #sel_queue <option value="-1">INCOMING</option>.
QUEUE_INCOMING = "-1"

EXPORTED_CSV_NAME = "MMCC_Calllog.csv"

logger = logging.getLogger("callgrade")


class BotChallengeError(Exception):
    """Raised when the portal's WAF (Incapsula) serves a challenge/incident
    page instead of the expected content. We never attempt to solve or
    bypass this; callers should retry with a fresh session."""


def raise_if_blocked(page: Page) -> None:
    try:
        blocked = page.locator("#main-iframe").count() > 0 or "Incapsula" in page.content()
    except Exception:
        blocked = False
    if blocked:
        raise BotChallengeError(f"WAF challenge page served at {page.url}")


def login(page: Page, base_url: str, username: str, password: str, timeout: int = 15) -> None:
    """Logs in, or does nothing if the session (persisted via the reused
    Chrome profile) is already authenticated — avoids landing on a stale
    dashboard that has no #Username field to fill."""
    page.goto(base_url)
    raise_if_blocked(page)

    try:
        username_field = page.locator("#Username")
        username_field.wait_for(state="visible", timeout=5000)
        username_field.fill(username)
        page.locator("#Password").fill(password)
        page.locator("#login").click()
        raise_if_blocked(page)
        logger.info("Submitted login form.")
    except PlaywrightTimeoutError:
        logger.info("No login form found — session already authenticated.")

    call_log_tab = page.locator("a", has_text="Call Log").first
    call_log_tab.wait_for(state="visible", timeout=timeout * 1000)
    call_log_tab.click()
    raise_if_blocked(page)
    logger.info("On Call Log page.")


def apply_search_filters(
    page: Page,
    from_date: str,
    to_date: str,
    show_recordings: bool = False,
    timeout: int = 15,
) -> None:
    """Sets the from/to date range and queue=INCOMING filter, optionally
    ticking Show Recordings, then submits the search form once (matching
    the portal's own single-POST behavior: all filter fields are submitted
    together via the search button, not applied individually)."""
    wait_ms = timeout * 1000

    from_field = page.locator("#from")
    from_field.wait_for(state="visible", timeout=wait_ms)
    from_field.fill(from_date)

    page.locator("#to").fill(to_date)

    page.locator("#sel_queue").select_option(QUEUE_INCOMING)

    show_rec_checkbox = page.locator("#show-rec")
    if show_rec_checkbox.is_checked() != show_recordings:
        show_rec_checkbox.click()

    search_button = page.locator(".search-form-btn")
    search_button.wait_for(state="visible", timeout=wait_ms)
    search_button.click()
    time.sleep(2)
    raise_if_blocked(page)

    result_info = page.locator(".search-info")
    result_text = result_info.first.inner_text().strip() if result_info.count() else "(no .search-info element found)"
    checkbox_now = page.locator("#show-rec").is_checked()
    event_now = page.locator("#event").input_value()
    row_count = page.locator("tr.dt-row").count()
    logger.info(
        f"Searched call log for {from_date} .. {to_date} (show_recordings requested={show_recordings}, "
        f"checkbox now checked={checkbox_now}, event={event_now}) -> {result_text!r}, {row_count} rows on this page"
    )


def download_monthly_csv(page: Page, download_dir: Path, from_date: str, to_date: str, timeout: int = 15) -> Path:
    """Sets the from/to date range on the Call Log page and exports the CSV.

    from_date / to_date: 'YYYY-MM-DD' strings. `to_date` should be the day
    AFTER the last day to include (the portal's range appears exclusive of
    the end date based on prior usage, e.g. one full day = from=D, to=D+1).
    """
    wait_ms = timeout * 1000
    apply_search_filters(page, from_date, to_date, show_recordings=False, timeout=timeout)

    export_button = page.locator(".export-form-btn")
    export_button.wait_for(state="visible", timeout=wait_ms)
    logger.info("Export triggered, waiting for CSV download...")
    with page.expect_download(timeout=60000) as download_info:
        export_button.click()
    raise_if_blocked(page)

    download = download_info.value
    dest = download_dir / EXPORTED_CSV_NAME
    download.save_as(dest)
    logger.info(f"Downloaded: {dest}")
    return dest
