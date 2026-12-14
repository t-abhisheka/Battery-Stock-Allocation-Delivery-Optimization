"""Project settings and secure credential storage.

Non-secret settings (username, paths, sampling/date parameters) live in
settings.ini. Secrets (portal password, Gemini API key) are stored in the
OS credential manager via `keyring` and never written to disk in plaintext.
"""
import configparser
from pathlib import Path

import keyring

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_FILE = PROJECT_ROOT / "settings.ini"

CHROME_PROFILE_WORKING_DIR = PROJECT_ROOT / "chrome_profile_working"

DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV_DIR = DATA_DIR / "raw_csv"
SAMPLES_DIR = DATA_DIR / "samples"
RECORDINGS_DIR = DATA_DIR / "recordings"
INTERIM_DIR = DATA_DIR / "interim"  # normalized mono WAVs, cached by recording filename
GOLD_DIR = DATA_DIR / "gold"  # human-scored gold set for evaluation/run_experiments.py
REPORTS_DIR = DATA_DIR / "reports"
LOGS_DIR = DATA_DIR / "logs"
RESULTS_DIR = DATA_DIR / "results"
SAMPLE_KB_DIR = PROJECT_ROOT / "kb_sample"

# Kept as the project's old name (pre-"Callgrade" rename) on purpose:
# changing it would make every already-stored portal password / Gemini key
# invisible to keyring, forcing a re-run of set-credentials/set-gemini-key.
KEYRING_SERVICE = "CallQualityMeter"
GEMINI_KEYRING_KEY = "__gemini_api_key__"

DEFAULT_SETTINGS = {
    "Portal": {
        "username": "",
        "base_url": "https://mcallcenter.mobitel.lk/",
        "chrome_user_data_dir": "",
        "chrome_profile_directory": "Default",
    },
    "Sampling": {
        # Minimum call duration (seconds) to keep a call eligible for sampling.
        "min_duration_sec": "20",
        # Target total number of sampled calls across all agents.
        "target_total_sample": "1000",
    },
    "Gemini": {
        "model": "gemini-3.8-flash",
        # Seconds to wait for an uploaded recording to finish processing
        # before giving up on that call's evaluation.
        "file_processing_timeout_sec": "120",
        # Retries on a transient Gemini error (503/429) before giving up.
        "max_retries": "4",
    },
    "Recordings": {
        # Concurrent recording downloads per call-log page.
        "max_workers": "5",
    },
    "Hybrid": {
        # Weight given to the rule-based (audio-feature) score when blending
        # it with the LLM's score, for the few criteria the rule baseline
        # can estimate at all. The rest of the weight goes to the LLM.
        "rule_weight": "0.3",
    },
    "Knowledge": {
        # Folder with the private knowledge base (01_KPIs/Scoring.md, ...).
        "path": "kb_private",
    },
}


def ensure_directories() -> None:
    for d in (RAW_CSV_DIR, SAMPLES_DIR, RECORDINGS_DIR, INTERIM_DIR, GOLD_DIR, REPORTS_DIR, LOGS_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_settings() -> configparser.ConfigParser:
    config = configparser.ConfigParser()
    config.read_dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        config.read(SETTINGS_FILE)
    return config


def knowledge_dir(override: str | None = None) -> Path:
    path = Path(override or load_settings().get("Knowledge", "path", fallback="kb_private"))
    return path if path.is_absolute() else PROJECT_ROOT / path


def save_settings(config: configparser.ConfigParser) -> None:
    with open(SETTINGS_FILE, "w") as f:
        config.write(f)


def get_portal_password(username: str) -> str | None:
    if not username:
        return None
    return keyring.get_password(KEYRING_SERVICE, username)


def set_portal_password(username: str, password: str) -> None:
    keyring.set_password(KEYRING_SERVICE, username, password)


def get_gemini_api_key() -> str | None:
    return keyring.get_password(KEYRING_SERVICE, GEMINI_KEYRING_KEY)


def set_gemini_api_key(api_key: str) -> None:
    keyring.set_password(KEYRING_SERVICE, GEMINI_KEYRING_KEY, api_key)
