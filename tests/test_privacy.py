import pytest

from interview_practice.evaluation.cases import load_cases
from interview_practice.privacy import mask_personal_data

CV = """Maria Kowalska
maria.kowalska@example.com | +49 151 23456789 | linkedin.com/in/mariak
Data scientist in Berlin. Built RAG with LangChain, Chroma and PyTorch.
References: John Smith, Head of ML."""


def test_a_cv_loses_the_person_and_keeps_the_skills():
    masked = mask_personal_data(CV)
    for private in ("Maria", "Kowalska", "example.com", "23456789", "mariak", "Smith"):
        assert private not in masked
    for useful in ("Data scientist in Berlin", "LangChain, Chroma and PyTorch", "Head of ML"):
        assert useful in masked
    assert masked.startswith("[name]\n[email] | [phone] | [profile link]")


@pytest.mark.parametrize("case", load_cases(), ids=lambda case: case.case_id)
def test_technical_answers_pass_unchanged(case):
    # Every evaluated answer is technical, so a replaced word would be a false alarm.
    assert mask_personal_data(case.answer) == case.answer


def test_documentation_links_stay():
    text = "I'd follow docs.python.org/3/library/ast.html for that."
    assert mask_personal_data(text) == text


def test_empty_text_needs_no_model():
    assert mask_personal_data("  ") == "  "
