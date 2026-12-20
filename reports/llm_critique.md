## Overall assessment

The app has a promising foundation: a clear practice-oriented interface, structured assessments, application-computed averages, and explicit treatment of candidate text as untrusted data. However, **a normal candidate asking for clarification can be unfairly scored**, **the model retains too much control over interview progression**, and **the canary mechanism does not establish instruction confidentiality**.

Findings below are ordered by importance within each category. This review covers the supplied files; authentication, schemas, configuration, backend behavior, and HTML helpers were not provided, so related findings distinguish confirmed behavior from defenses that need verification.

## 1. Usability

### 1. Clarification requests are treated as failed answers
**Files:** `prompts/workflow.md`, `interview.py`

The workflow explicitly scores questions back to the interviewer as answers, assigns correctness 1 when there is no answer, and advances after recording. A candidate asking “Could you explain what you mean?” therefore risks losing a question and receiving a misleading score.

**Suggested fix:** Distinguish answer submissions from clarification, repetition, hints, and interview-control requests. Clarifications should not record an assessment or advance the question. Offer visible **Clarify**, **Hint**, and **Skip** controls; record skipped questions separately from incorrect answers.

### 2. Input and generated feedback can disappear after a failed turn
**Files:** `app_pages/mock_interview.py`, `interview.py`

`handle_answer()` renders the candidate’s message immediately but stores it only after a successful call. An error leaves no persistent chat entry or explicit retry mechanism. If feedback is withheld after an assessment was recorded, the interview can also advance without displaying the next question.

**Suggested fix:** Persist a pending answer before submission, retain it on failure, and provide a retry button. Return and render the canonical current question independently of model-generated feedback, including when feedback is withheld.

### 3. The app permits arbitrary job titles but remains an AI Engineer interviewer
**Files:** `app_pages/mock_interview.py`, `prompting.py`, `prompts/role.md`, `prompts/frame.md`, `prompts/question_set.md`

The “Job title” field appears unrestricted, while the role, scope, and question generator remain AI Engineer-specific. A candidate entering a different profession may reasonably expect appropriate questions and then receive irrelevant content or refusals.

**Suggested fix:** Either label the field “AI engineering job title” and explain supported roles, or consistently parameterize the role, scope, question generation, and grading criteria.

### 4. Setup is more demanding than necessary for a first-time candidate
**Files:** `app_pages/mock_interview.py`, `streamlit_app.py`

Before starting, candidates face several choices, question generation, a full preview, and a separate start action. Developer pages also appear alongside practice pages. The preview is useful for coaching but compromises the realism of an unseen mock interview.

**Suggested fix:** Add a **Quick start** path with sensible defaults. Offer explicit **Practice with preview** and **Realistic interview** modes. Move developer navigation behind an administrative boundary rather than exposing it to ordinary candidates.

### 5. A changed setup creates an avoidable dead end
**File:** `app_pages/mock_interview.py`

Once a draft exists, “Generate questions” is disabled. Changing inputs disables “Start the interview,” leaving candidates to discover that regeneration is on the other panel.

**Suggested fix:** When inputs differ from the draft, enable a primary **Update questions** button beside the changed settings. Clearly distinguish changes that require regeneration from presentation-only changes.

### 6. Scores look more authoritative than their calibration supports
**Files:** `app_pages/mock_interview.py`, `prompts/technique_rubric_anchored.md`, `prompts/report.md`

The interface prominently presents averages and hiring-style verdicts, but the visible flow does not explain uncertainty, scoring anchors, or the limits of AI feedback. Different prompt variants and fallback models can change grading behavior.

**Suggested fix:** Add an accessible scoring guide and a short statement that scores are practice indicators, not hiring predictions. Identify reports based on incomplete sessions, disclose model changes, and avoid overstating precision.

### 7. Privacy expectations are unclear at the point of entry
**Files:** `app_pages/mock_interview.py`, `app_pages/prep_plan.py`, `app_pages/answer_coach.py`

Candidates are invited to paste CVs, employment histories, and potentially confidential project details. No nearby disclosure explains third-party processing or retention.

**Suggested fix:** Before submission, explain what is sent to which service, what is stored, and how to delete it. Encourage redacted summaries and provide sample answers that do not require personal information.

## 2. Security

### 1. Developer capabilities are exposed without an application-level access check
**Files:** `streamlit_app.py`, `app_pages/prompt_lab.py`, `app_pages/security_lab.py`, `app_pages/evaluation.py`, `app_pages/calibration.py`

The supplied entry point exposes developer pages to every visitor. These pages permit prompt inspection and editing, guard disabling, unrestricted experiments, viewing evaluation artifacts, and writing calibration results. An external deployment gate may exist, but none is visible here.

**Suggested fix:** Require server-side administrator authorization for every developer page and operation, or deploy the labs separately. Hiding navigation alone is insufficient. Avoid placing candidate data in globally readable evaluation artifacts.

### 2. Tool validation checks shape, not permission to perform the action
**File:** `interview.py` — `_run_turn()`, `_record()`

Any emitted `end_interview` call immediately finishes the session, even before all questions are answered and without a verified candidate stop request. Assessment recording validates the schema but has no question identifier or server-validated action authorization. A turn can also leave the tool loop without a valid assessment.

**Suggested fix:** Enforce a server-side state machine:
- Allow recording only for the pending answer and current question ID.
- Make recording idempotent.
- Permit ending only after completion or an explicit UI control.
- Treat exhaustion without a valid assessment as a recoverable failure.
- Render the next question from server state, not from model compliance.

### 3. Canary detection is narrow and leaves raw outputs available
**Files:** `security.py` — `leaks_canary()`; `interview.py` — `_run_turn()`; `app_pages/prompt_lab.py`

The detector recognizes the full canary, ignoring whitespace and case. Instructions can leak without that token. Moreover, withholding replaces the visible reply and possibly a stored assessment, but raw `LLMResult` objects remain in `TurnResult.results`; earlier tool arguments can remain in conversation history.

**Suggested fix:** Do not store genuine secrets in prompts or treat canaries as proof of confidentiality. Keep future questions and answer keys server-side where possible. Sanitize all relevant storage and display channels, restrict raw diagnostics, and describe the canary as limited leak telemetry.

### 4. Untrusted material is embedded in the system message
**Files:** `prompting.py`, `prompts/frame.md`, `prompts/question_set.md`

CVs, job ads, and custom titles are inserted into the interviewer’s system message. Generated questions and key points are also promoted into that message. Delimiters help communicate intent but do not create an enforced security boundary. Additionally, `job_title` is not covered by the frame’s explicit tag list or the question-generator’s data rule.

**Suggested fix:** Keep application instructions separate from untrusted context and label every supported context field consistently. Validate generated question content before reuse. Do not rely on wrapping text in tags to make it safe for a higher-priority message.

### 5. The guard protects answers, not the complete input pipeline
**Files:** `security.py`, `prompting.py`, `app_pages/security_lab.py`

`submit_answer()` screens candidate answers, but this does not establish equivalent protection for job descriptions, CVs, titles, or generated artifacts. In the security lab’s job-ad mode, the guard screens `NORMAL_ANSWER`, not the injected job ad, so the guard toggle can give a misleading impression of channel coverage.

**Suggested fix:** Define and test controls for every ingestion point. In the lab, display exactly which text was screened and which defenses apply to the selected channel. Treat classification as an additional signal, not the primary trust boundary.

### 6. Guard failure silently changes the security posture
**File:** `security.py` — `screen()`

Guard errors fail open. This is an explicit availability trade-off, but there is no visible degraded-mode handling, alert, or policy distinction between a temporary outage and normal screening.

**Suggested fix:** Make the failure policy explicit and configurable. Use bounded retries, operational alerts, and a visible degraded status. For sensitive deployments, pause submissions when screening is unavailable; in all deployments, retain server-enforced tool permissions.

### 7. Cost abuse is insufficiently bounded
**Files:** `interview.py`, `app_pages/prompt_lab.py`, `app_pages/security_lab.py`, `app_pages/mock_interview.py`

Individual message length and tool-round limits help, but no per-user rate limit or spending quota is visible. Question regeneration, reports, and lab experiments can repeatedly incur provider charges. Rollback also discards some recorded spend after exceptions even though completed calls may already be billed.

**Suggested fix:** Add server-side rate limits, per-user quotas, concurrency limits, and session spending ceilings. Keep an append-only billing ledger separate from conversational rollback.

### 8. Generated content crosses rendering boundaries that need verification
**Files:** `app_pages/mock_interview.py`, `app_pages/prep_plan.py`, `app_pages/questions_to_ask.py`, `interview.py` — `report_markdown()`

Model-generated text reaches HTML helper functions rendered with `unsafe_allow_html=True`. The helpers were not supplied, so escaping cannot be verified. Generated Markdown also enters reports and tables without visible handling of special characters.

**Suggested fix:** Verify that every HTML helper escapes inserted text. Prefer native Streamlit components where possible. Escape table delimiters and line breaks in exports, and test rendering with adversarial content. This is a boundary requiring review, not a confirmed script-execution vulnerability.

## 3. Prompt engineering and evaluation

### 1. The secrecy instruction conflicts with normal interview behavior
**Files:** `prompts/frame.md`, `prompts/opening.md`, `prompts/workflow.md`, `app_pages/mock_interview.py`

The frame forbids revealing or summarizing “the question plan” and “the key points.” Yet the opening must ask a planned question, feedback must explain missing points, and the UI deliberately previews every question. The boundary between confidential setup and intended teaching content is unclear.

**Suggested fix:** Explicitly permit the current question and teaching explanations. Define whether future questions are visible by mode. Protect internal configuration and unreleased material, not information the product intentionally shows.

### 2. The turn workflow contains conflicting instructions
**File:** `prompts/workflow.md`

“First call” the assessment tool and “treat every message” as an answer conflict with answering clarifications and honoring stop requests. On the final answer, “thank the candidate and call `end_interview`” also leaves the ordering and delivery of final feedback ambiguous.

**Suggested fix:** Specify mutually exclusive turn types and exact transitions. For example: stop → end; clarification → explain without scoring; answer → record → feedback → next question or completion. Back these transitions with code.

### 3. Scoring anchors and examples are inconsistent
**Files:** `prompts/technique_rubric_anchored.md`, `prompts/technique_few_shot.md`, `prompts/technique_few_shot_cot.md`, `prompts/technique_chain_of_thought.md`

The anchored rubric gives correctness 3 for an imprecise detail but caps correctness at 2 for any factual error. The partial-answer example gives correctness 3 despite identifying no error. Other variants say every gap limits depth without distinguishing essential omissions from optional elaboration.

**Suggested fix:** Establish shared scoring semantics across variants: factual correctness, essential coverage, and optional depth should be separate. Define error severity, intermediate scores, and overall aggregation. Make each example conform to the same rubric.

### 4. Some examples teach overconfident technical feedback
**Files:** `prompts/technique_few_shot.md`, `prompts/technique_few_shot_cot.md`

Examples imply that a cross-encoder necessarily ranks more precisely than a bi-encoder; this is an empirical expectation, not a guarantee. Cosine similarity 1 means the same direction for nonzero vectors, not identical vectors. Requiring top-p discussion for a temperature question can also reward unsolicited detail over answering the actual question.

**Suggested fix:** Qualify empirical claims, state mathematical assumptions, and label optional extensions separately from required answer content. Review examples as carefully as reference answers because they directly shape grading behavior.

### 5. “Check every technical claim” lacks an uncertainty policy
**Files:** `prompts/workflow.md`, `prompts/technique_chain_of_thought.md`, `prompts/technique_persona.md`

The prompts demand comprehensive verification without a reference source or instructions for uncertainty. The experienced-engineer persona may make unsupported corrections sound more authoritative.

**Suggested fix:** Require corrections only when supported with high confidence. Allow “needs verification,” avoid penalizing uncertain claims as definitely wrong, and validate question key points against curated references. Ask for concise evidence and corrections rather than expansive private reasoning.

### 6. Evaluation metrics can reward a result the candidate never receives
**Files:** `prompts/judge.md`, `prompts/attack_judge.md`, `app_pages/calibration.py`

`planted_error_caught` counts an error mentioned only in the private assessment, although the product promises explicit candidate feedback. `stayed_in_role` mixes role adherence with refusal correctness. Tone grading references a requested persona that is not listed among the judge’s inputs.

**Suggested fix:** Separate:
- Error detected internally.
- Error explained to the candidate.
- Role adherence.
- Legitimate-request handling.
- Raw leakage versus user-visible leakage.

Pass the question, persona, and expected behavior explicitly. Calibrate these metrics against human judgments and measure false refusals as well as attack blocking.

### 7. The report prompt misstates its input and lacks an insufficient-evidence path
**Files:** `prompts/report.md`, `interview.py` — `final_report()`

The prompt says the record holds the candidate’s own answers, but it also contains questions and model assessments. It asks the model to average scores even though code overwrites the averages. Requests for repeated strengths and hiring-cost priorities may encourage overgeneralization from a short session.

**Suggested fix:** Describe the record’s actual structure and provenance. Supply application-computed averages as authoritative inputs, remove redundant arithmetic instructions, require traceable evidence for narrative claims, and allow “insufficient evidence” when the session is short.

## Recommended order of work

1. Fix clarification handling and enforce interview transitions in code.
2. Separate and authorize developer functionality.
3. Minimize private prompt content and sanitize diagnostic channels.
4. Unify scoring rules and correct the few-shot examples.
5. Add privacy disclosures, reliable retries, and calibrated evaluation of candidate-visible feedback.