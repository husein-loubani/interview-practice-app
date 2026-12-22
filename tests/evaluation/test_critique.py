from interview_practice import config
from interview_practice.evaluation.critique import CRITIQUE_PATHS, critique_bundle, run_critique
from interview_practice.texts import load_prompt
from tests.conftest import fake_result


def test_critique_bundle_has_prompts_and_no_secrets():
    bundle = critique_bundle(CRITIQUE_PATHS)
    assert load_prompt("frame")[:80] in bundle and "web/src/components/InterviewRoom.tsx" in bundle
    assert bundle.startswith("<project>") and "sk-or-" not in bundle


def test_run_critique_uses_claude(make_backend):
    backend = make_backend([fake_result("1. Usability: ...")])
    text = run_critique(backend)
    assert text.startswith("1.") and backend.requests[0]["model"] == config.CRITIQUE_MODEL
