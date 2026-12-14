"""Per-run JSONL result files: one line per call so a crashed run can resume."""
import json
import logging
from pathlib import Path

from src import config

log = logging.getLogger("callgrade")


def result_path(method: str, model: str, run: str) -> Path:
    safe = lambda s: str(s).replace("/", "_").replace("\\", "_")
    return config.RESULTS_DIR / f"{safe(method)}_{safe(model)}_run{safe(run)}.jsonl"


def append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # a crash can leave a cut last line: start a new line so this record is not glued onto it
    lead = ""
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            lead = "" if f.read(1) == b"\n" else "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(lead + json.dumps(record, ensure_ascii=False) + "\n")


def load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                out[rec["id"]] = rec
            except (json.JSONDecodeError, KeyError, TypeError):
                log.warning("skipping unreadable line %d in %s", n, path)
    return out
