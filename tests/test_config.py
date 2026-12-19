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


def test_main_model_is_the_higher_capability_option():
    assert config.DEFAULT_MODEL == "anthropic/claude-sonnet-5.5"


def test_guard_and_first_judge_come_from_another_provider():
    family = config.DEFAULT_MODEL.split("/")[0]
    assert config.GUARD_MODEL.split("/")[0] != family
    assert config.SECOND_JUDGE_MODEL.split("/")[0] == family


def test_embedding_model_is_the_briefs_recommended_default():
    assert config.EMBEDDING_MODEL == "qwen/qwen3-embedding-8b"
    # Vectors from different models cannot share a collection, so its name carries the model.
    assert "8b" in config.MEMORY_COLLECTION


def test_every_openrouter_chat_model_has_a_failover():
    assert config.FALLBACK_MODELS[config.DEFAULT_MODEL] == ("openai/gpt-6-luna",)
    assert config.REFUSAL_FALLBACKS[config.DEFAULT_MODEL] in config.OPENROUTER_CHAT_MODELS


def test_question_memory_uses_the_instruction_it_was_tuned_with():
    assert "same thing" in config.EMBEDDING_INSTRUCTION and "instruct" in config.MEMORY_COLLECTION
