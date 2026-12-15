"""The company's knowledge base: a folder of Markdown files.

Nothing about any one company lives in code. `01_KPIs/Scoring.md` holds the
tables the program reads; every other .md file is guidance for the model.
"""
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

MAX_CHARS = 200_000
SCORING_FILE = "01_KPIs/Scoring.md"
AGENTS_FILE = "03_Company/Agent Types.md"
SKIP_NAMES = {"Example_Call_Template.md", "README.md"}
SIGNALS = ("talk_balance", "silence", "pace")


class KnowledgeError(Exception):
    pass


@dataclass(frozen=True)
class Kpi:
    number: int
    name: str
    category: int
    levels: tuple  # levels[0] is the failing one
    na_allowed: bool


@dataclass(frozen=True)
class Field:
    name: str
    description: str
    choices: tuple


@dataclass(frozen=True)
class Special:
    flag: str
    when: str
    exclude: bool
    na_fails: tuple


@dataclass(frozen=True)
class Knowledge:
    guide: str
    reference: tuple  # ((relative path, text), ...)
    kpis: tuple
    points: dict  # category -> points by number of failed KPIs
    fields: tuple
    do_not_score: tuple
    specials: tuple
    agent_types: dict
    audio_kpis: dict = field(default_factory=dict)  # KPI number -> audio signal

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:12]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Knowledge":
        d = json.loads(text)
        return cls(
            guide=d["guide"],
            reference=tuple(tuple(r) for r in d["reference"]),
            kpis=tuple(Kpi(**{**k, "levels": tuple(k["levels"])}) for k in d["kpis"]),
            points={int(c): tuple(p) for c, p in d["points"].items()},
            fields=tuple(Field(**{**f, "choices": tuple(f["choices"])}) for f in d["fields"]),
            do_not_score=tuple(d["do_not_score"]),
            specials=tuple(Special(**{**s, "na_fails": tuple(s["na_fails"])}) for s in d["specials"]),
            agent_types=d["agent_types"],
            audio_kpis={int(n): s for n, s in d["audio_kpis"].items()},
        )


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise KnowledgeError(f"{path.name} is not saved as UTF-8. Open it and save it again as UTF-8.")


def _rows(text: str, columns: int) -> list[list[str]]:
    """Data rows of the first Markdown table in `text` (header and divider dropped)."""
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("|")]
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in lines[2:]]
    for row in rows:
        if len(row) != columns:
            raise KnowledgeError(f"A table row needs {columns} columns: | {' | '.join(row)} |")
    return rows


def _list(cell: str, sep: str = ",") -> tuple:
    return tuple(x.strip() for x in cell.split(sep) if x.strip() not in ("", "-"))


def _parse_scoring(text: str) -> dict:
    parts = re.split(r"^## +(.+?)\s*$", text, flags=re.M)
    sections = {title.lower(): body for title, body in zip(parts[1::2], parts[2::2])}
    try:
        kpis = tuple(
            Kpi(int(no), name, int(cat), _list(levels), na.lower() == "yes")
            for no, name, cat, levels, na in _rows(sections["kpis"], 5)
        )
        points = {int(cat): tuple(int(p) for p in _list(values)) for cat, values in _rows(sections["points"], 2)}
        fields = tuple(Field(n, d, _list(c, ";")) for n, d, c in _rows(sections["call fields"], 3))
        do_not_score = tuple(flag for flag, _when in _rows(sections["do not score"], 2))
        specials = tuple(
            Special(flag, when, exclude.lower() == "yes", tuple(int(n) for n in _list(na_fails)))
            for flag, when, exclude, na_fails in _rows(sections["special cases"], 4)
        )
        audio_kpis = {int(no): signal for no, signal in _rows(sections["audio kpis"], 2)} if "audio kpis" in sections else {}
    except KeyError as e:
        raise KnowledgeError(f"Scoring.md has no '## {e.args[0]}' section.")
    except ValueError as e:
        raise KnowledgeError(f"Scoring.md has a cell that should be a number: {e}")

    if not kpis:
        raise KnowledgeError("Scoring.md lists no KPIs.")
    if len({k.number for k in kpis}) != len(kpis):
        raise KnowledgeError("Scoring.md uses a KPI number twice.")
    for kpi in kpis:
        if len(kpi.levels) < 2:
            raise KnowledgeError(f"KPI {kpi.number} needs at least two levels.")
        if not points.get(kpi.category):
            raise KnowledgeError(f"Scoring.md has no points row for category {kpi.category}.")
    for no, signal in audio_kpis.items():
        if signal not in SIGNALS:
            raise KnowledgeError(f"Audio KPI {no} uses unknown signal '{signal}'. Use one of: {', '.join(SIGNALS)}.")
        if no not in {k.number for k in kpis}:
            raise KnowledgeError(f"Audio KPI {no} is not in the KPIs table.")
    return dict(
        kpis=kpis, points=points, fields=fields, do_not_score=do_not_score, specials=specials, audio_kpis=audio_kpis
    )


def load_knowledge(root: Path) -> Knowledge:
    scoring = root / SCORING_FILE
    if not scoring.is_file():
        raise KnowledgeError(f"{SCORING_FILE} is missing from the knowledge base.")

    guide, reference, agent_types = [], [], {}
    for path in sorted(root.rglob("*.md")):
        name = path.relative_to(root).as_posix()
        if name == SCORING_FILE or path.name in SKIP_NAMES:
            continue
        if name == AGENTS_FILE:
            agent_types = {agent: kind for agent, kind in _rows(_read(path), 2)}
        elif name.startswith("01_KPIs/"):
            guide.append(_read(path))
        else:
            reference.append((name, _read(path)))

    guide_text = "\n\n".join(guide)
    if len(guide_text) + sum(len(t) for _, t in reference) > MAX_CHARS:
        raise KnowledgeError(f"The knowledge base is too large (over {MAX_CHARS:,} characters).")
    return Knowledge(guide=guide_text, reference=tuple(reference), agent_types=agent_types, **_parse_scoring(_read(scoring)))
