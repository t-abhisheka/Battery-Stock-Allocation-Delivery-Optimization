import dataclasses

from src import config
from src.evaluation.improvement_round import mask_numbers, split
from src.prompts import guide_for_role, instruction, regrade_request
from src.scoring.knowledge import load_knowledge

k = load_knowledge(config.SAMPLE_KB_DIR)
GUIDE = """Judge the opening. It differs for XA and XB agents. For XA only the first line counts.

| Level | XA | XB |
|---|---|---|
| Poor | Rude | Same as XA; or late |

| Agent | Example |
|---|---|
| XA | Hello |
| XB | Yes |

- For XA: is it hurried?
- For everyone: is it clear?"""


def test_guide_keeps_only_own_role_and_resolves_references():
    xb = guide_for_role(GUIDE, "XB", ["XA", "XB"])
    assert "| Poor | Rude; or late |" in xb and "| Level | XB |" in xb
    assert "| XB | Yes |" in xb and "| XA | Hello |" not in xb
    assert "hurried" not in xb and "is it clear?" in xb
    assert "Judge the opening. It differs for XA and XB agents." in xb and "first line" not in xb
    xa = guide_for_role(GUIDE, "XA", ["XA", "XB"])
    assert "| Poor | Rude |" in xa and "hurried" in xa


def test_guide_unchanged_for_unknown_role():
    assert guide_for_role(GUIDE, "unknown", ["XA", "XB"]) == GUIDE


def test_steps_are_cumulative():
    kb = dataclasses.replace(k, guide=GUIDE, agent_types={"a": "XA", "b": "XB"})
    control, schema = regrade_request(kb, "control", "XB")
    assert control == instruction(kb, "M2-grade", agent_type="XB") and "fields" not in schema.model_fields
    order = lambda s: list(s.model_fields["grades"].annotation.model_fields["kpi_1"].annotation.model_fields)
    assert order(schema) == ["level", "evidence", "reason"]
    text, schema = regrade_request(kb, "facts", "XB")
    assert "hurried" not in text and list(schema.model_fields)[0] == "fields"
    assert order(schema) == ["evidence", "reason", "level"]


def test_split_is_seeded_stratified_and_complete():
    roles = {f"R{i:02}": "XA" if i < 6 else "XB" for i in range(46)}
    s = split(roles)
    assert s == split(roles) and sorted(s["dev"] + s["test"]) == sorted(roles)
    assert sum(roles[i] == "XA" for i in s["dev"]) == 2


def test_mask_numbers_hides_phone_numbers_only():
    assert mask_numbers("call 077 123 4567 at 10, 45 lakhs") == "call [number] at 10, 45 lakhs"
