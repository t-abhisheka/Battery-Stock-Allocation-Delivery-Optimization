"""Logging configuration shared by every stage/CLI command."""
import logging
import sys
from datetime import datetime

from src.config import LOGS_DIR, ensure_directories


def setup_logging(name: str = "callgrade") -> logging.Logger:
    ensure_directories()
    log_file = LOGS_DIR / f"{datetime.now():%Y-%m-%d}.log"

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s", "%H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
