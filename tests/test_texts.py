import pytest

from interview_practice.texts import load_prompt


def test_load_prompt_reads_package_file():
    assert load_prompt("role").startswith("You are the interviewer")


def test_missing_prompt_raises():
    with pytest.raises(FileNotFoundError):
        load_prompt("does_not_exist")
