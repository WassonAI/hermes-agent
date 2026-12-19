"""Blueprint-to-skill relationships, independent of the generic catalog/renderer tests."""
from pathlib import Path

import pytest

from cron.blueprint_catalog import CATALOG, fill_blueprint, get_blueprint

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("key,skill", [
    ("important-mail", "email-inbox-triage"),
    ("weekly-review", "weekly-review-planning"),
])
def test_task_blueprint_loads_procedure(key, skill):
    blueprint = get_blueprint(key)
    assert blueprint is not None, key
    assert skill in blueprint.skills
    if key == "weekly-review":
        assert skill in fill_blueprint(blueprint, {})["prompt"]


def test_every_blueprint_skill_is_bundled():
    bundled = {path.parent.name for path in (REPO / "skills").rglob("SKILL.md")}
    for blueprint in CATALOG:
        assert set(blueprint.skills) <= bundled, blueprint.key
