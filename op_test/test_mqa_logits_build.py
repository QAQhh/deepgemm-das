"""Protect source registration and include ownership for non-paged MQA."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mqa_build_checks', ROOT / 'tools/check_mqa_logits_build.py')
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)


def test_current_source_groups_and_includes():
    checks.check(ROOT)


def test_source_registry_detects_unregistered_translation_unit(tmp_path, monkeypatch):
    config = checks.load_build_config(ROOT)
    for group in config['SOURCE_GROUPS'].values():
        for source in group:
            path = tmp_path / source
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    rogue = tmp_path / checks.FP8 / 'unregistered.cu'
    rogue.parent.mkdir(parents=True, exist_ok=True)
    rogue.touch()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match='unclassified sources:.*unregistered.cu'):
        config['_validate_source_groups']()


def test_source_registry_detects_duplicate_registration(monkeypatch):
    config = checks.load_build_config(ROOT)
    config['GFX938_SOURCES'].append(config['GFX936_GFX938_SHARED_SOURCES'][0])
    monkeypatch.chdir(ROOT)
    with pytest.raises(RuntimeError, match='duplicate sources:'):
        config['_validate_source_groups']()
