"""Lightweight HTTP client that reuses an already-authenticated browser
session's cookies for the repetitive parts of the pipeline (table
pagination, recording downloads), instead of driving a full browser for
every single request.

Login (and the CSV export, which relies on the browser's own download
manager) still go through Patchright in portal_scraper.py. Everything here
is a plain requests.Session carrying the same cookies the browser already
has — the same authenticated identity, just without re-rendering a full
page for every click. We never attempt to solve or generate WAF challenge
cookies ourselves; if a request comes back as a challenge page, we raise
and let the caller fall back/retry via the browser.
"""
import concurrent.futures
import logging
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from patchright.sync_api import BrowserContext, Page

logger = logging.getLogger("callgrade")


class WAFBlockedError(Exception):
    """Raised when an HTTP response looks like a WAF challenge/incident
    page rather than the expected content."""


def session_from_context(context: BrowserContext, page: Page) -> requests.Session:
    """Builds a requests.Session carrying the browser context's current
    cookies and User-Agent, so subsequent plain HTTP calls look like a
    continuation of the same authenticated browser session."""
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    for cookie in context.cookies():
        session.cookies.set(cookie["name"], cookie["value"], domain=cookie.get("domain"))
    try:
        user_agent = page.evaluate("() => navigator.userAgent")
        session.headers.update({"User-Agent": user_agent})
    except Exception:
        pass
    return session


def _check_html_blocked(response: requests.Response) -> None:
    snippet = response.text[:2000]
    if "Incapsula" in snippet or "main-iframe" in snippet:
        raise WAFBlockedError(f"WAF challenge page served at {response.url}")


def get_call_log_page(
    session: requests.Session,
    base_url: str,
    from_date: str,
    to_date: str,
    page_id: int,
    page_sz: int = 100,
    timeout: int = 30,
) -> str:
    params = {
        "page": "call_log",
        "from": from_date,
        "to": to_date,
        "agent": "",
        "callerId": "",
        "queue": "-1",  # INCOMING
        "event": "CALL_COMPLETED",
        "page-sz": page_sz,
        "page-id": page_id,
        "show-rec": "on",
    }
    resp = session.get(f"{base_url.rstrip('/')}/index.php", params=params, timeout=timeout)
    resp.raise_for_status()
    _check_html_blocked(resp)
    return resp.text


def parse_rows(html: str, base_url: str) -> list[tuple[str, str | None]]:
    """Mirrors recordings.extract_rows but parses raw HTML instead of
    reading live Selenium elements. Table layout (0-indexed td.gt-row):
    0 Id, ... 11 Recording, 12 Download link (a.btn_download href).

    Selenium's get_attribute("href") resolves relative URLs to absolute
    ones automatically; raw HTML attributes may be relative, so we resolve
    them against base_url ourselves here.
    """
    soup = BeautifulSoup(html, "html.parser")
    results = []
    for row in soup.select("tr.dt-row"):
        cells = row.select("td.gt-row")
        if len(cells) < 13:
            continue
        call_id = cells[0].get_text(strip=True)
        link = cells[12].find("a")
        href = link.get("href") if link else None
        recording_url = urljoin(base_url, href) if href else None
        results.append((call_id, recording_url))
    return results


def download_recording(session: requests.Session, recording_url: str, dest: Path, timeout: int = 30) -> None:
    resp = session.get(recording_url, timeout=timeout)
    resp.raise_for_status()
    content_type = resp.headers.get("Content-Type", "")
    if "text/html" in content_type:
        raise WAFBlockedError(f"Expected audio, got HTML at {recording_url}")
    dest.write_bytes(resp.content)


def fetch_recordings_for_sample_http(
    session: requests.Session,
    base_url: str,
    from_date: str,
    to_date: str,
    sampled_ids,
    output_dir: Path,
    page_sz: int = 100,
    max_pages: int = 5000,
    page_pause_sec: float = 0.5,
    max_workers: int = 5,
) -> dict:
    """max_workers controls how many recordings are downloaded concurrently
    per page. Kept modest by default: real browsing never does bulk
    simultaneous downloads, so higher concurrency is a stronger automation
    signal to the WAF — this is a speed/risk trade-off, not something to
    push arbitrarily high."""
    remaining = {str(x) for x in sampled_ids}
    found: dict[str, str] = {}
    output_dir.mkdir(parents=True, exist_ok=True)

    for page_id in range(max_pages):
        if not remaining:
            break

        html = get_call_log_page(session, base_url, from_date, to_date, page_id, page_sz)
        rows = parse_rows(html, base_url)
        if not rows:
            logger.info(f"No rows on page-id={page_id}; stopping pagination.")
            break
        if not any(url for _, url in rows):
            logger.warning(f"page-id={page_id} has rows but no recording links.")

        to_download = []
        for call_id, recording_url in rows:
            if call_id in remaining:
                if not recording_url:
                    logger.warning(f"Call {call_id} has no recording available; skipping.")
                    remaining.discard(call_id)
                    continue
                filename = recording_url.split("f=")[-1]
                dest = output_dir / filename
                if dest.exists():
                    found[call_id] = filename
                    remaining.discard(call_id)
                else:
                    to_download.append((call_id, recording_url, filename, dest))

        if to_download:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(download_recording, session, url, dest): (call_id, filename)
                    for call_id, url, filename, dest in to_download
                }
                for future in concurrent.futures.as_completed(future_map):
                    call_id, filename = future_map[future]
                    future.result()  # re-raises (e.g. WAFBlockedError) on failure
                    found[call_id] = filename
                    remaining.discard(call_id)

        logger.info(f"page-id={page_id}: matched {len(found)}/{len(found) + len(remaining)} so far, {len(remaining)} remaining.")
        time.sleep(page_pause_sec)

    if remaining:
        logger.warning(f"{len(remaining)} sampled call IDs had no matching row in the table.")

    return found
