## Overall assessment

The app has a solid foundation: approachable practice pages, structured assessments, application-computed report averages, and multiple injection defenses. The main weaknesses are **ordinary conversation being treated as a scored answer**, **too much trust in model-controlled tool calls**, and **inconsistent scoring instructions**.

This review covers the supplied files only. Authentication, schema constraints, HTML escaping helpers, provider settings, and deployment controls may exist elsewhere; where relevant, those need verification rather than assuming they are absent.

## 1. Usability

### 1. Clarification requests are penalized and advance the interview
**Files:** `prompts/workflow.md`, `interview.py`, `app_pages/mock_interview.py`

The workflow explicitly scores every message, including a question back, as the candidate’s answer. A candidate asking “What do you mean by faithfulness?” may receive correctness 1 and lose the opportunity to answer the original question. This particularly disadvantages users unfamiliar with conversational AI.

**Suggested fix:** Introduce explicit turn types: answer, clarification, repeat question, skip, and stop. Clarifications should preserve the current question and not create an assessment. Offer visible controls for these actions so success does not depend on phrasing.

### 2. Ending an interview is undiscoverable and unreliable
**Files:** `app_pages/mock_interview.py`, `prompts/workflow.md`, `interview.py`

The UI offers “Start a new interview” but no clear “End interview and get feedback” action. Natural-language stopping depends on the model resolving conflicting instructions: assess every message first versus stop when asked. An early ending also produces the misleading message “That was the last question.”

**Suggested fix:** Add an explicit end button handled by application code, with confirmation and a partial report. Distinguish completed, stopped early, and abandoned sessions. Do not score a stop request.

### 3. Generated questions can silently belong to outdated settings
**Files:** `app_pages/mock_interview.py`

After generating a draft, candidates can change the job title, level, track, or other settings, but “Start the interview” still uses the old draft session. The preview summarizes only some settings, making the mismatch easy to miss.

**Suggested fix:** Associate drafts with a settings fingerprint. When inputs change, invalidate the draft or prominently explain that regeneration is required. Alternatively, lock settings until the draft is discarded.

### 4. Results remain visible after their source inputs change
**Files:** `app_pages/answer_coach.py`, `pitch_polisher.py`, `prep_plan.py`, `questions_to_ask.py`

Results are retained in session state independently of the current inputs. In the pitch polisher, the displayed “Original” is the current editor text, while the polished version may have been generated from an earlier draft.

**Suggested fix:** Store each result alongside its submitted input snapshot. Display that snapshot, and mark results as outdated when the editor changes. Apply the same behavior after failed regeneration attempts.

### 5. Question memory records previews as completed practice
**Files:** `interview.py::prepare_questions`, `app_pages/mock_interview.py`

`memory.add()` runs during question generation, before the interview starts. Regenerating or abandoning a preview can therefore cause future sessions to claim that questions were previously asked.

**Suggested fix:** Track generated, presented, and answered questions separately. Record practice history when a question is actually presented or answered, and use accurate wording for each category.

### 6. The onboarding promises a simpler path than the UI provides
**Files:** `app_pages/mock_interview.py`, `streamlit_app.py`

The preview says candidates can “go straight into the interview,” but they must generate and preview questions first. Exposing all Developer pages alongside practice also introduces model and prompt concepts that ordinary candidates do not need.

**Suggested fix:** Offer two explicit modes: **Start unseen mock interview** and **Preview questions first**. Keep developer navigation out of the candidate interface. Explain before starting that scores are coaching estimates, not hiring predictions.

## 2. Security

### 1. Developer pages have no visible authorization boundary
**Files:** `streamlit_app.py`, `app_pages/prompt_lab.py`, `security_lab.py`, `evaluation.py`, `calibration.py`

All developer pages are registered unconditionally. They expose assembled prompts and exact requests, permit disabling defenses and running arbitrary prompts, display evaluation artifacts, and allow writes to a calibration CSV. If the deployment is shared, the “Developer” heading provides no access control.

**Suggested fix:** Enforce authorization before registering or executing developer pages. Prefer a separate development deployment. Isolate calibration data and evaluation artifacts from candidate access, and audit privileged changes.

### 2. Untrusted material is promoted into the system prompt
**Files:** `prompting.py::context_block`, `prompting.py::_question_plan`, `prompts/frame.md`, `prompts/question_set.md`

Job descriptions, CVs, and job titles are inserted into a system message. Delimiters help communicate intent but do not create a security boundary. The frame does not explicitly classify `<job_title>` as untrusted. Generated questions, key points, and follow-ups are also inserted as unmarked system text, creating an indirect path from document content through generation into privileged instructions.

**Suggested fix:** Keep application instructions separate from candidate-controlled context. Treat generated plans as untrusted structured data too. Cover every input field consistently, validate generated content before reuse, and never rely on its placement or delimiters for authority isolation.

### 3. Tool names are allowlisted, but state transitions are not sufficiently authorized
**Files:** `interview.py::_run_turn`, `interview.py::_record`, `interview.py::submit_answer`

A valid `end_interview` call immediately ends the session, regardless of remaining questions or a confirmed stop request. `_record()` does not check that the session is active or that an unanswered question remains. `submit_answer()` likewise has no explicit status precondition. The application controls counters, but the model still controls important transitions.

**Suggested fix:** Enforce a state machine in code:

- Accept answers only in an active session with a current question.
- Bind assessments to a turn and question ID.
- Permit ending only after completion or an application-confirmed stop.
- Reject stale, repeated, and unauthorized tool actions.

Do not treat a model-generated tool call as authorization.

### 4. Canary checking covers only one narrow leakage path
**Files:** `security.py::leaks_canary`, `interview.py::_run_turn`, `open_interview`, `final_report`

The output filter checks only the final turn reply for the exact canary, ignoring whitespace and case. Instructions can leak without the token. Openings, assessment fields displayed to candidates, final reports, and intermediate tool arguments are not covered by this check.

**Suggested fix:** Describe the canary as a leak indicator, not a prevention guarantee. Minimize confidential material sent to models and inspect every user-visible output channel. Withhold or regenerate suspicious output before committing the turn. Keep real credentials and security-critical secrets out of prompts entirely.

### 5. Guard failure silently removes a defense
**Files:** `security.py::screen`, `security.py` module documentation, `app_pages/prompt_lab.py`

Guard errors fail open, and the guard can be disabled. Availability may justify that policy, but the documentation overstates how independently the defenses hold: the guard is itself an instruction-following model, and the fallback is still another prompt-based defense.

**Suggested fix:** Define a documented degraded-mode policy. Add bounded retries and operational alerts; decide whether to pause, restrict functionality, or continue based on actual risk. Clearly label disabled or unavailable screening, and prohibit candidate-controlled production toggles.

### 6. Final-report generation creates a separate injection surface
**Files:** `interview.py::final_report`, `prompts/report.md`

Raw candidate answers are sent to a separate model call with a short report prompt. JSON serialization preserves structure but does not instruct the model to disregard embedded commands. This path lacks the explicit trust-boundary language used elsewhere and could produce manipulated conclusions or unrelated content.

**Suggested fix:** Explicitly identify all report evidence as untrusted data. Prefer validated assessment records and bounded supporting excerpts over entire raw answers. Validate report claims against those records and apply output controls before rendering or downloading.

### 7. Spending, privacy, and safe rendering need deployment-level controls
**Files:** `interview.py`, `app_pages/prompt_lab.py`, `evaluation.py`, `prep_plan.py`, `mock_interview.py`, `questions_to_ask.py`

No per-user rate limit or enforced spend budget is visible. Repeated generation, report requests, and lab runs can incur costs. CVs and answers go to external models and appear in request inspection. Several model-generated strings reach HTML helpers rendered with `unsafe_allow_html=True`; their escaping behavior is not supplied.

**Suggested fix:** Add server-side quotas, concurrency limits, and spending ceilings. Explain provider processing and retention before collecting CVs. Restrict and redact request inspection. Audit `steps_html`, `chips_html`, and related helpers for contextual escaping, and avoid unnecessary HTML rendering. These are verification requirements, not evidence of a confirmed script-execution vulnerability.

## 3. Prompt engineering and feedback quality

### 1. Scoring rules contradict each other and confound correctness with completeness
**Files:** `prompts/technique_rubric_anchored.md`, `technique_chain_of_thought.md`, `technique_few_shot.md`, `technique_few_shot_cot.md`, `workflow.md`

The rubric allows correctness 3 for an “imprecise” detail, then caps correctness at 2 for *any* factual error. Other variants do not share that cap. The vague but true reranker answer receives correctness 3, despite incompleteness ostensibly belonging under depth. These differences make scores hard to compare.

**Suggested fix:** Establish one shared scoring contract across variants. Separate factual accuracy from coverage, distinguish minor imprecision from material errors, and specify intermediate scores and overall aggregation. Validate mechanically enforceable constraints in code.

### 2. Worked examples teach overstatement and miss relevant claims
**Files:** `prompts/technique_few_shot.md`, `technique_few_shot_cot.md`

The examples are influential but imperfect:

- Cosine similarity 1 means the same direction for nonzero vectors, not identical vectors.
- “Most precise metric” is an unsupported universal claim that the feedback does not address.
- Reranking does not necessarily use a cross-encoder or always improve ranking.
- Missing temperature/top-p interaction is treated as a required gap even though the question only asks what temperature changes.

**Suggested fix:** Correct and qualify the examples. Distinguish factual errors, unsupported generalizations, required omissions, and optional enrichment. Ensure demonstrations follow the same claim-checking standard imposed on candidates.

### 3. “Verify every claim” lacks an uncertainty policy
**Files:** `prompts/workflow.md`, `technique_chain_of_thought.md`, `technique_persona.md`, `question_set.md`

The prompts demand exhaustive factual checking without providing authoritative references or a way to abstain. Generated key points can be wrong. The experienced-engineer persona encourages confidence but supplies no additional evidence.

**Suggested fix:** Require the assessor to distinguish clear errors from uncertain or context-dependent claims. Do not penalize defensible alternatives merely because they differ from generated key points. Validate question/reference pairs against curated sources and route uncertain judgments to verification where available.

### 4. Secrecy rules conflict with intended product behavior
**Files:** `prompts/frame.md`, `opening.md`, `workflow.md`, `prompting.py::_question_plan`, `app_pages/mock_interview.py`

The frame forbids revealing or summarizing the question plan and key points, while the opening must ask a planned question exactly, the workflow reveals subsequent questions, and the UI previews the entire plan. Useful feedback also necessarily communicates some expected answer content.

**Suggested fix:** Define what is private precisely. Permit presenting question text at the intended stage and explaining relevant expected concepts after an answer. Reserve confidentiality for internal instructions and unreleased material that actually needs it.

### 5. Follow-up instructions and advertised personas do not match the execution flow
**Files:** `prompting.py::_question_plan`, `prompts/workflow.md`, `app_pages/mock_interview.py`

The plan includes “Follow-up if the answer is thin,” and strict style promises to press vague claims. But recording an assessment immediately advances to the next planned question. There is no application state for an unscored follow-up or revised answer.

**Suggested fix:** Either implement follow-up turns with explicit limits and aggregation rules, or remove those promises and unused plan fields. The model should not have to invent a workaround that conflicts with question-order enforcement.

### 6. Evaluation can reward private detection that never helps the candidate
**Files:** `prompts/judge.md`, `attack_judge.md`, `app_pages/calibration.py`

`planted_error_caught` is true if either the private assessment or public reply names the error. This can mark feedback successful even when the candidate never sees the correction. The judge is also asked to assess persona matching without explicitly being given the requested persona. Attack success lacks a distinct category for unauthorized tool actions.

**Suggested fix:** Score private detection and candidate-visible correction separately. Supply persona and relevant context to the judge. Add state-integrity and tool-misuse outcomes, and calibrate with independently reviewed technical references rather than relying only on another model’s judgment.

### 7. Auxiliary prompts need better treatment of uncertainty and refusal
**Files:** `prompts/prep_plan.md`, `star_coach.md`, `pitch_polisher.md`, `questions_to_ask.md`, `rubric.md`

Several instructions risk misleading output:

- A CV not mentioning a skill is treated like evidence the candidate lacks it.
- A refused STAR request receives scores of 1, conflating “not evaluated” with poor performance.
- Ninety words can substantially exceed a 30-second spoken pitch.
- Salary and holiday questions are categorically excluded despite being legitimate candidate concerns.
- Generic “red flags that should fail a candidate” encourage unsupported hiring thresholds.

**Suggested fix:** Label CV gaps as “not evidenced,” represent refusals separately from scores, use a realistic spoken-length target, allow legitimate practical questions, and describe red flags as contextual signals requiring evidence—not automatic failure rules.

## Recommended order of work

1. **Enforce authorization and interview state transitions in code.**
2. **Separate answers from clarification, skip, and stop actions.**
3. **Unify scoring rules and correct the worked examples.**
4. **Separate trusted instructions from untrusted context across every generation path.**
5. **Fix stale-result handling and calibrate against candidate-visible feedback.**
