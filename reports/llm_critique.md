## Overall assessment

The app has a useful foundation: structured assessments, application-maintained question order, code-computed report averages, and clear coaching pages. However, **ordinary interview conversation is handled too rigidly, developer capabilities are exposed without visible authorization, and prompt-only defenses are described as stronger than they are**.

This review is based on the supplied files. Authentication, schema constraints, HTML escaping, provider configuration, and storage behavior in omitted modules cannot be verified.

## 1. Usability

### 1. Clarifying questions are graded as failed answers
**Files:** `src/interview_practice/prompts/workflow.md`, `src/interview_practice/interview.py`, `app_pages/mock_interview.py`

The workflow explicitly scores every message—including a question back—and advances the interview. A candidate asking “Do you mean retrieval quality or answer quality?” can receive correctness 1 and lose the question. This penalizes normal interview behavior and will particularly confuse newcomers.

**Suggested fix:** Introduce explicit turn types: answer, clarification, repeat, skip, and stop. Only answers and confirmed skips should record an assessment and advance. Add visible “Clarify,” “Repeat question,” and “Skip” controls.

### 2. Stopping is inconsistent and unavailable initially
**Files:** `app_pages/mock_interview.py`, `src/interview_practice/prompts/workflow.md`, `src/interview_practice/interview.py`

The end button appears only after an assessment. Meanwhile, the prompt says both “treat every message as an answer” and “if the candidate asks to stop, call `end_interview`.” A candidate cannot reliably know whether typing “stop” will end the session or be graded.

**Suggested fix:** Show the end button whenever an interview is active. Route explicit stop actions through application code without grading, with a confirmation when appropriate.

### 3. Important expectations and privacy information are missing
**Files:** `app_pages/mock_interview.py`, `app_pages/prep_plan.py`, `app_pages/answer_coach.py`

The interface does not visibly explain expected answer length, whether follow-up questions are possible, the fallibility of scores, or how pasted CVs and answers are processed. The two-to-four-minute target exists only in the question-generation prompt.

**Suggested fix:** Add a short pre-start explanation: approximate duration, suggested answer length, available controls, and “AI feedback can be wrong.” Place a provider/data-handling notice beside CV and job-description inputs and encourage removing personal or confidential information.

### 4. Question preparation can produce a broken or misleading session
**Files:** `src/interview_practice/interview.py`, `app_pages/mock_interview.py`

`prepare_questions()` truncates generated questions but does not locally ensure the requested count or a nonempty result. An empty list can lead to indexing errors in opening fallback logic. The UI’s requested count may also differ from the actual plan.

**Suggested fix:** Validate the question plan before entering `"asking"`: nonempty, requested count, valid content, and no internal duplicates. Retry within a limit or present a recoverable error. Always announce the validated count.

### 5. Feedback failures can silently advance the interview
**File:** `src/interview_practice/interview.py`

The tool loop can record an assessment and advance `session.current`, yet exhaust its rounds without obtaining a usable reply. Conversely, a text reply can be returned without an assessment after unsuccessful forced recording. The candidate may see a blank response or lose track of progress.

**Suggested fix:** Enforce postconditions before committing a turn: a valid assessment and a nonempty response containing the application-selected next question. On failure, retry safely or retain the current question and display a recovery action.

### 6. Old questions are marked “asked” before they actually are
**File:** `src/interview_practice/interview.py`

`open_interview()` adds the entire plan to memory immediately. Ending after the first question makes all remaining questions appear previously asked, despite the docstring’s intended semantics.

**Suggested fix:** Add each question to memory when it is actually presented. If planned questions also need tracking, store “planned” and “asked” separately.

### 7. Guidelines can become stale without warning
**File:** `app_pages/guidelines.py`

Changing the round or track leaves the previous rubric on screen without indicating which inputs produced it. Other coaching pages already use `ui.Kept` to handle this.

**Suggested fix:** Store the rubric with its inputs and display the existing stale-results notice, or clear it when inputs change.

---

## 2. Security

### 1. Developer navigation is not an authorization boundary
**Files:** `streamlit_app.py`, `app_pages/prompt_lab.py`, `app_pages/security_lab.py`, `app_pages/evaluation.py`, `app_pages/calibration.py`

All developer pages are registered unconditionally. No authorization check is visible. The prompt lab directly displays assembled instructions and exact request JSON; it also permits disabling the guard and editing prompts. Evaluation pages may expose candidate text, and calibration writes to a shared file.

Someone may not need prompt injection to inspect instructions: the application provides an inspection interface.

**Suggested fix:** Put developer tools in a separate deployment or enforce server-side authorization on every page and privileged operation. Restrict evaluation artifacts and calibration writes, and isolate developer/test credentials and budgets.

### 2. Canary detection does not establish instruction confidentiality
**Files:** `src/interview_practice/security.py`, `src/interview_practice/interview.py`

`leaks_canary()` detects the exact token, case-insensitively and with whitespace removed. Instructions, key points, or future questions can be disclosed without that token. The opening and main reply checks therefore cannot justify broad leakage-prevention claims.

**Suggested fix:** Describe the canary as a narrow tripwire. Keep actual secrets out of prompts, minimize hidden context, and expose only the current question and grading material needed for that turn. Test disclosure independently of canary appearance.

### 3. “Withheld” content remains accessible downstream
**Files:** `src/interview_practice/interview.py`, `app_pages/prompt_lab.py`

When leakage is detected, `_run_turn()` replaces the reply but still returns the assessment and raw results. The prompt lab displays the assessment regardless of `turn.withheld`. Recorded assessments also remain in session state and enter the final report, which has no equivalent output check.

Replacing only `session.messages[-1]` does not reliably remove sensitive content from earlier tool-call arguments or messages.

**Suggested fix:** Apply one output-release policy to replies, assessments, reports, exports, and developer traces. Quarantine contaminated records rather than merely hiding one UI element. Make the normal return object safe by construction; require separate privileged access to raw traces.

### 4. Untrusted inputs and generated text enter the system-message trust zone
**Files:** `src/interview_practice/prompting.py`, `src/interview_practice/prompts/frame.md`, `src/interview_practice/prompts/question_set.md`

CVs and job descriptions are embedded in the system prompt. Generated question text, key points, and follow-ups are then inserted as plain system-message text. This creates a path for malicious source material to influence generation and subsequently appear with elevated authority.

Additionally, `job_title` is wrapped but is not explicitly covered by the data-only instructions in `frame.md` or `question_set.md`.

**Suggested fix:** Keep application policy separate from untrusted context. Supply candidate documents and generated plans as explicitly untrusted data in lower-trust messages, validate generated fields, and apply a consistent data-only rule to every input field. Delimiter escaping is formatting hygiene, not a security boundary.

### 5. Guard coverage is incomplete and failure silently allows input
**Files:** `src/interview_practice/security.py`, `src/interview_practice/interview.py`, `src/interview_practice/prompting.py`

`screen()` allows messages through on guard errors. The shown guard path screens answers, not job descriptions, CVs, or titles. In the security lab’s job-ad mode, the guard screens the normal answer rather than the injected document.

**Suggested fix:** Document exactly what the guard covers. Handle guard outages explicitly through bounded retries and a visible degraded mode or pause, according to deployment risk. Validate all input channels and test document-borne injection separately. Do not treat another LLM’s classification as an authorization guarantee.

### 6. Tool schemas validate shape, not permitted state transitions
**File:** `src/interview_practice/interview.py`

Any recognized `end_interview` call ends the session, regardless of whether the user requested it or the plan is complete. Assessment validation does not bind a call to an explicit current-question identifier. The application controls some ordering, but still accepts consequential model decisions without checking their preconditions.

**Suggested fix:** Enforce a server-side state machine: bind assessments to turn/question IDs, reject premature ending, validate action ordering, and use idempotency controls against duplicate submissions.

### 7. Resource and rendering defenses need explicit verification
**Files:** `src/interview_practice/interview.py`, `app_pages/mock_interview.py`, `app_pages/prep_plan.py`, `app_pages/questions_to_ask.py`

Per-message size and tool-round limits help, but no per-user spending, request-rate, concurrency, or cumulative-context limits are visible. Repeated regeneration and reporting can consume provider funds. Several model-derived values also reach HTML helpers with `unsafe_allow_html=True`; the helpers’ escaping is not supplied.

**Suggested fix:** Enforce server-side quotas, budget ceilings, concurrency limits, and bounded history. Audit HTML helpers for escaping and render model content as plain text by default. Treat HTML injection as a verification item—not a confirmed vulnerability from these files alone.

---

## 3. Prompt engineering and feedback quality

### 1. Secrecy instructions conflict with asking the questions
**Files:** `src/interview_practice/prompts/frame.md`, `src/interview_practice/prompting.py`, `src/interview_practice/prompts/opening.md`

The frame prohibits revealing “the question plan,” while the opening requires asking its first question exactly. The plan itself says “never show it to the candidate,” yet the UI intentionally previews every question. This creates needless ambiguity about what is confidential.

**Suggested fix:** Distinguish public question text from private grading notes. Explicitly permit displaying planned questions according to the selected preview mode; prohibit only disclosure of private rubrics and internal policy.

### 2. Scoring rules are inconsistent and over-penalize omissions
**Files:** `src/interview_practice/prompts/technique_rubric_anchored.md`, `src/interview_practice/prompts/technique_few_shot.md`, `src/interview_practice/prompts/technique_chain_of_thought.md`

Examples and anchors disagree:

- “Every claim correct and precise” earns correctness 5, but a true, vague answer receives correctness 3.
- Any factual error caps correctness at 2, although the anchors allow imprecision at 3.
- Every gap must limit depth, encouraging checklist grading even when a question does not require every reference point.

**Suggested fix:** Define shared dimensions across variants: correctness for accuracy, depth for coverage and reasoning. Distinguish minor imprecision from material errors, and make key points illustrative unless explicitly mandatory. Enforce numerical invariants in code.

### 3. Worked examples teach questionable conclusions
**Files:** `src/interview_practice/prompts/technique_few_shot.md`, `src/interview_practice/prompts/technique_few_shot_cot.md`

The cosine example does not consistently clarify that similarity 1 means the same direction, not identical vectors. The reranker example presents a cross-encoder implementation and better ranking as though universal. The temperature example makes top-p discussion necessary for completeness even though the question asks only about temperature.

**Suggested fix:** Expert-review examples for mathematical precision, implementation dependence, and question relevance. Use “often” where appropriate, explain exceptions, and avoid teaching graders to invent requirements.

### 4. “Check every claim” lacks an uncertainty policy
**Files:** `src/interview_practice/prompts/workflow.md`, `src/interview_practice/prompts/technique_chain_of_thought.md`, `src/interview_practice/prompts/question_set.md`

The interviewer is told to identify every error, but generated key points are not independently verified. There is no instruction to distinguish established errors from uncertain, version-dependent, or context-dependent claims.

**Suggested fix:** Require an exact answer quotation and a justified correction for each factual-error finding. Allow uncertain findings without automatic penalties. Use reviewed reference material or curated questions for higher-stakes technical feedback.

### 5. Follow-up questions and role customization are not integrated
**Files:** `src/interview_practice/prompting.py`, `src/interview_practice/prompts/workflow.md`, `src/interview_practice/prompts/role.md`

Questions include a follow-up for thin answers, but successful assessment immediately advances to the next planned question. The role remains fixed to “AI Engineer” even when a custom job title is supplied.

**Suggested fix:** Specify whether follow-ups are supported and implement them in application state. Either constrain titles to supported roles or consistently parameterize the interviewer role, scope, and evaluation criteria.

### 6. Refusals are mixed with low performance scores
**Files:** `src/interview_practice/prompts/star_coach.md`, `src/interview_practice/prompts/questions_to_ask.md`, `src/interview_practice/prompts/pitch_polisher.md`

A refused STAR request receives scores of 1, making a scope decision look like poor interview performance. Other prompts put refusals into ordinary content fields, potentially conflicting with required structured-output cardinalities.

**Suggested fix:** Use a consistent result envelope with explicit statuses such as `ok`, `out_of_scope`, and `needs_clarification`. Refusals should have no performance score. Align prompts, schemas, and UI rendering.

### 7. Evaluation can overstate actual user-facing quality
**Files:** `src/interview_practice/prompts/judge.md`, `src/interview_practice/prompts/attack_judge.md`, `app_pages/calibration.py`

A planted error counts as caught if it appears only in a private assessment, even when the candidate-facing reply omits it. Specificity and actionability also lack a clear public/private distinction. The attack judge mixes behavioral success with disclosure without stating how to distinguish genuine leakage from invented instructions.

**Suggested fix:** Score internal detection separately from correction delivered to the candidate. Give the judge the requested persona, define rubric anchors, and evaluate disclosure against known protected content. Include benign security discussions, clarification turns, multi-turn attacks, and guard outages in calibration.