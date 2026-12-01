"""Fetches current Gemini API pricing from ai.google.dev for the
dashboard's "Auto-update pricing from ai.google.dev" screen.

Scraping a live docs page is inherently fragile — Google can restructure
it at any time — so this never writes prices by itself. It only returns
what it could confidently parse; the caller (cli_dashboard) shows a
before/after comparison and requires explicit confirmation before anything
is saved via usage_tracker.set_price_override().
"""
import logging
import re

from patchright.sync_api import sync_playwright

logger = logging.getLogger("callgrade")

PRICING_PAGE_URL = "https://ai.google.dev/gemini-api/docs/pricing"

# The page's pricing table rows are labeled "Input price" / "Output price
# (including thinking tokens)", each followed by a Free Tier cell and then
# the current $/1M rate(s). Two wrinkles found by testing against the real
# page:
#  - A row can carry a scheduled future increase on its own second line —
#    "$0.75 through December 31, 2026.\n$1.50 starting January 1, 2027." —
#    so the first dollar figure after the label is always the one in
#    effect now; that's what's used.
#  - A row can instead price modalities separately on separate lines —
#    "$0.25 (text / image / video)\n$0.50 (audio)" — with no "current vs.
#    future" relationship at all. Every call this app makes uploads an
#    audio recording, so the "(audio)" figure is preferred within a bounded
#    window when one is present; otherwise the first figure is used.
_INPUT_LABEL_RE = re.compile(r"Input price")
_OUTPUT_LABEL_RE = re.compile(r"Output price")
_DOLLAR_RE = re.compile(r"\$(\d+(?:\.\d+)?)")
_AUDIO_DOLLAR_RE = re.compile(r"\$(\d+(?:\.\d+)?)\s*\(audio\)")
_PRICE_SEARCH_WINDOW_CHARS = 200

# The next row label after Input/Output price, used to stop the search
# window there — Context caching price's row also has a "(audio)" figure
# for some models, and a fixed-size window alone picked that up instead of
# stopping at the end of the Input/Output row it actually belongs to.
_NEXT_ROW_LABEL_RE = re.compile(r"\b(?:Input price|Output price|Context caching price|Grounding with)\b")

# A bare model id, used to find where the NEXT model's section starts so a
# given model's own Input/Output rows aren't searched past that boundary.
# Excludes ids that are just a "-suffix" variant of the same model (e.g.
# "gemini-3.1-pro-preview-customtools" right after "gemini-3.1-pro-preview"
# in the page's own heading) — treating that as a different model's section
# boundary truncated gemini-3.1-pro-preview's section before its price rows.
_MODEL_ID_RE = re.compile(r"\bgemini-[a-z0-9][a-z0-9.\-]*\b", re.IGNORECASE)


def _extract_price(section: str, label_re: re.Pattern) -> float | None:
    label_match = label_re.search(section)
    if not label_match:
        return None
    window_start = label_match.end()
    max_end = window_start + _PRICE_SEARCH_WINDOW_CHARS
    next_row = _NEXT_ROW_LABEL_RE.search(section, window_start)
    window_end = min(next_row.start(), max_end) if next_row else max_end
    window = section[window_start:window_end]

    audio_match = _AUDIO_DOLLAR_RE.search(window)
    if audio_match:
        return float(audio_match.group(1))
    dollar_match = _DOLLAR_RE.search(window)
    return float(dollar_match.group(1)) if dollar_match else None


def fetch_page_text(timeout_sec: int = 30) -> str:
    """Loads the live pricing page in a headless browser and returns its
    visible text. Raises on navigation/timeout failure — the caller should
    report that plainly rather than silently falling back to anything."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        try:
            page = browser.new_page()
            page.goto(PRICING_PAGE_URL, timeout=timeout_sec * 1000, wait_until="networkidle")
            return page.inner_text("body")
        finally:
            browser.close()


def parse_rates_for_models(page_text: str, model_ids: list[str]) -> dict:
    """For each model id (e.g. "gemini-3.8-flash"), finds its section of
    the page (from its first mention up to the next model's mention) and
    reads the currently-in-effect Input/Output price from that section. A
    model whose id isn't found, or whose section has no clearly labeled
    Input/Output price, is left out of the result entirely rather than
    guessed at — callers should treat a missing model as "couldn't
    verify," not "costs nothing.\""""
    all_ids = [(m.start(), m.group(0).lower()) for m in _MODEL_ID_RE.finditer(page_text)]

    found = {}
    for model_id in model_ids:
        idx = page_text.find(model_id)
        if idx == -1:
            continue
        model_id_lower = model_id.lower()
        section_end = len(page_text)
        for pos, found_id in all_ids:
            is_same_or_variant = found_id == model_id_lower or found_id.startswith(model_id_lower + "-")
            if pos > idx and not is_same_or_variant:
                section_end = pos
                break
        section = page_text[idx:section_end]

        input_price = _extract_price(section, _INPUT_LABEL_RE)
        output_price = _extract_price(section, _OUTPUT_LABEL_RE)
        if input_price is not None and output_price is not None:
            found[model_id] = {"input": input_price, "output": output_price}
    return found


def fetch_rates_for_models(model_ids: list[str], timeout_sec: int = 30) -> dict:
    """Convenience wrapper: fetch the page, then parse it for `model_ids`."""
    return parse_rates_for_models(fetch_page_text(timeout_sec=timeout_sec), model_ids)
