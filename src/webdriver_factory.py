"""Browser construction via Patchright, a patched Playwright build with
extra stealth patches against bot/automation detection.

Patchright launches real Chrome (not a bundled Chromium) through a
persistent context, so profile/cookie persistence works the same way a
normal Chrome user-data-dir does: install the browser once with
`patchright install chrome`.
"""
import shutil
from dataclasses import dataclass
from pathlib import Path

from patchright.sync_api import BrowserContext, Page, Playwright, sync_playwright


def reset_working_profile(pristine_dir: str, working_dir: Path) -> None:
    """Recreates `working_dir` as a fresh copy of `pristine_dir`.

    Chrome writes session cookies back into whatever profile directory it
    runs with. If every retry attempt reused the same directory, a blocked
    attempt's own (now-suspect) session data would carry into the next
    attempt instead of starting clean. This keeps the pristine profile
    (refreshed only from the user's real browsing) untouched, and gives
    every attempt a disposable copy to write into instead.
    """
    if working_dir.exists():
        shutil.rmtree(working_dir)
    shutil.copytree(pristine_dir, working_dir)


@dataclass
class BrowserSession:
    """Owns the Playwright driver connection, the persistent browser
    context, and the single page used throughout a pipeline run."""

    playwright: Playwright
    context: BrowserContext
    page: Page

    def close(self) -> None:
        self.context.close()
        self.playwright.stop()


def build_driver(
    download_dir: Path,
    headless: bool = True,
    user_data_dir: str = "",
    profile_directory: str = "Default",
) -> BrowserSession:
    """Launches real Chrome with a persistent profile and returns the
    session wrapping it.

    `profile_directory` mirrors Selenium's old `--profile-directory` flag,
    but Playwright's persistent-context model has no equivalent concept of
    multiple named profiles inside one user-data-dir: each directory passed
    in is itself the profile. For a non-default profile name we therefore
    nest it under `user_data_dir` (matching where Chrome itself stores named
    profiles on disk) rather than the root.
    """
    download_dir.mkdir(parents=True, exist_ok=True)

    profile_dir = Path(user_data_dir) / profile_directory if user_data_dir else download_dir / "_patchright_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)

    playwright = sync_playwright().start()
    context = playwright.chromium.launch_persistent_context(
        str(profile_dir),
        channel="chrome",
        headless=headless,
        accept_downloads=True,
        downloads_path=str(download_dir),
        no_viewport=True,
        args=["--disable-gpu", "--no-sandbox"],
    )
    page = context.pages[0] if context.pages else context.new_page()
    return BrowserSession(playwright=playwright, context=context, page=page)
