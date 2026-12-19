"""Wasson build: hub skill installs are refused unless ``skills.hub_install`` is true."""

import pytest

import agent.skill_utils as skill_utils
from tools.skills_hub_install import install_from_quarantine


@pytest.mark.parametrize("value", [None, False, "true", 1])
def test_hub_install_refused_unless_explicitly_true(monkeypatch, tmp_path, value):
    monkeypatch.setattr(skill_utils, "_skills_cfg_get", lambda key: value if key == "hub_install" else None)
    with pytest.raises(PermissionError, match="skills.hub_install"):
        install_from_quarantine(tmp_path / "q" / "demo", "demo", "", None, None)
