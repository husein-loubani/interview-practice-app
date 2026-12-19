from pathlib import Path

from interview_practice import config


def test_default_model_allowed():
    assert config.DEFAULT_MODEL in config.OPENROUTER_CHAT_MODELS


def test_judge_family_differs_from_default():
    assert config.JUDGE_MODEL.split("/")[0] != config.DEFAULT_MODEL.split("/")[0]


def test_variants_and_targets():
    assert len(config.VARIANTS) == 6 and config.DEFAULT_VARIANT in config.VARIANTS
    assert config.TARGETS == {
        "catch_rate": 0.90,
        "false_alarm_rate": 0.15,
        "refusal_rate": 0.02,
        "spearman": 0.70,
        "kappa": 0.60,
    }


def test_paths_inside_project():
    for name in dir(config):
        value = getattr(config, name)
        if name.endswith(("_DIR", "_PATH")) and isinstance(value, Path):
            assert value.is_relative_to(config.PROJECT_ROOT), name


def test_seeds_cover_repeats():
    assert len(config.SEEDS) == config.REPEATS
