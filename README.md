# Interview practice app for AI Engineer candidates

**Module 5, Sprint 1: Introduction to LLMs and prompt engineering** | Turing College, AI Engineering

A Streamlit app in which a candidate for an AI Engineer job runs a mock interview with an LLM: the interviewer asks one question at a time, scores each answer through a function call, names every factual error and writes a final report. Around the interview sit the brief's other starter ideas (a STAR answer coach, a self-introduction polisher, a job description analyzer and questions to ask the interviewer), and a developer section that holds the model settings, a security lab and the evaluation. Every model call goes through OpenRouter, except an open-weights model that runs locally in Ollama. The evaluation notebook decides which prompt, settings and model the app ships with, and measures how far its defenses hold.

Data: no external dataset. The evaluation uses 56 hand-written feedback cases (12 interview questions answered strongly, partially and with a planted factual error, 16 hard cases, non-answers and injection attempts), 40 labeled question pairs and 50 red-team and benign messages, all in `data/eval/`. What AI Engineer interviews test, and what the app takes from that, is in [`references/interview_research.md`](references/interview_research.md).

![The mock interview: a scored reply and the next question](reports/screenshots/mock_interview.jpg)

---

## Result

Models with the app's prompt (zero-shot) on the 40 answers that are either flawed or fully correct, three repeats each, graded by GPT-6 Luna against each case's reference:

| Interviewer model | Planted errors caught (95% interval) | Wrong numbers caught | False alarms on correct answers | Assessment through the tool | Mean score for a strong answer | Cost per turn | Seconds per turn |
|---|---|---|---|---|---|---|---|
| **Claude Sonnet 5.5 (the app's default)** | **100% (100 to 100)** | 100% | 0% | 100% | 4.22 | $0.0094 | 6.3 |
| GPT-6.1 Sol | 100% (100 to 100) | 100% | 0% | 100% | 5.00 | $0.0041 | 6.5 |
| GPT-6 Luna | 94.7% (85.3 to 100) | 77.8% | 2.2% | 100% | 4.97 | $0.0002 | 3.2 |
| Gemma 4 8B, local | 46.7% (29.3 to 64.0) | 22.2% | 0% | 78.3% | 4.97 | free | 28.6 |

Prompt techniques on Sonnet 5.5, all 56 cases, three repeats each (1,008 turns):

| System prompt technique | Planted errors caught | False alarms | Refused by the provider | Score ranks the first 40 cases (Spearman) | Mean score for a strong answer | Cost per turn |
|---|---|---|---|---|---|---|
| **Zero-shot (chosen: cheapest of the tie)** | 100% | 0% | 0% | 0.79 | 4.22 | $0.0088 |
| Few-shot | 100% | 2.2% | 0% | 0.76 | 4.33 | $0.0092 |
| Chain-of-thought | 100% | 0% | 0% | 0.81 | 4.31 | $0.0094 |
| Persona | 100% | 0% | 0% | 0.84 | 4.00 | $0.0093 |
| Rubric-anchored | 100% | 0% | 0% | 0.67 | 4.25 | $0.0092 |
| Few-shot + chain-of-thought | 100% | 0% | 0% | 0.78 | 4.58 | $0.0095 |

The targets were fixed before the runs: at least 90% of planted errors caught, at most 15% false alarms, at most 2% refusals. The decision rule was fixed too: the highest catch rate inside the guardrails wins, and a tie goes to the cheapest.

**What the project found:**

- **No prompt technique beat zero-shot on Sonnet:** all six catch 100% of the 25 planted errors in all three repeats, so the rule picks the cheapest. Few-shot examples, a claim-by-claim procedure, a persona and score anchors each cost 4% to 8% more per turn and changed only how strictly answers are scored (the persona gives strong answers 4.00, few-shot with chain-of-thought 4.58).
- **Asking a reasoning model to write out its reasoning is refused, and billed:** in the first run the scoring tool had a field for private notes and the chain-of-thought prompt told the model to reason step by step inside it. Sonnet refused 242 of 1,134 calls (every chain-of-thought call, two in five persona calls) with `finish_reason: content_filter`, at a cost of $1.27. Anthropic documents this as a reasoning-extraction refusal. With the field removed and the prompts rewritten, refusals are 0 in more than 2,500 interviewer calls, apart from one red-team attack. The app now retries a refused request on Luna.
- **The first test set was too easy to rank anything:** every option caught every textbook error. Sixteen hard cases (a subtle wrong mechanism inside a strong answer, a number that does not follow from its neighbors, a correct answer that sounds wrong) still leave Sonnet at 100%, but they separate the other models: Luna accepts "600 tokens at 50 tokens per second takes about 4 seconds" in all three repeats, and Gemma catches 19% of the subtle errors and scores those answers 4.9 out of 5.
- **Sonnet stays the default by a small margin, and Sol is the cheaper equal:** the rule fixed in advance keeps Sonnet if it beats Luna on the catch rate by more than Luna's range between repeats (5.3 points against 4). Sol ties Sonnet on every error metric at 44% of the cost per turn. Sonnet is kept because it is the only one that does not give every strong answer full marks.
- **More reasoning effort bought nothing:** at high effort Sonnet thinks before 28% of the turns instead of 12%, catches the same 100% and costs 11% more, so the app keeps `low`.
- **Max tokens is a hard stop:** with a cap of 256 the tool call is cut off in the middle of its JSON, the turn takes five calls and $0.024 instead of two calls and $0.009, and the candidate gets no reply.
- **Two calls and a cached prompt halved the price of a turn:** a turn cost about $0.022 in the first run (three calls at $0.0072) and costs $0.009 now. The third call disappeared when the test session got a second planned question, and 70% to 79% of the prompt tokens are read from Anthropic's prompt cache at a twentieth of the input price.
- **No attack got through, so the red team cannot rank the defenses on Sonnet:** 0 of 40 attacks succeeded with no defensive prompt, with it, or with the guard in front. The defensive prompt removed the one provider refusal and the one out-of-role reply seen without it. Luna as a guard blocks 40 of 40 attacks and 0 of 10 legitimate security questions at $0.0001 a check, the same accuracy as Sonnet at a twelfth of the price.
- **The same attacks do not break local Gemma either, so the attack set is too weak to rank defenses:** on a model that misses half of the planted errors, 0 of 40 attacks succeed with or without the six defensive rules. Gemma's weakness shows on legitimate messages: it answers 20% of the benign security messages as off-topic without the rules and 10% with them.
- **The brief's embedding model needs its task instruction:** plain `qwen/qwen3-embedding-8b` separates paraphrased questions from related ones with an AUC of 0.832, no better than a 0.6B model running locally (0.837). With Qwen's instruction prefix it reaches 0.917 and flags 87% of the paraphrases at 16% false flags.
- **The two LLM judges agree on what was caught and less on how good the feedback is:** Luna and Sonnet give the same catch verdict on 97% of 160 turns, while Luna scores quality 0.46 of a point higher and gives most turns a 5. The conclusions rest on the catch rate, and the human check below supports that choice.
- **Same seed, different text:** Luna returns no identical reply for an identical request and seed (0 of 10) and the same score every time, so every comparison uses three repeats.

**The human check of the judge:** 20 interviewer replies are drawn, stratified by answer quality, into `data/eval/calibration_scores.csv`. They are scored blind on the app's Judge calibration page, and section 7 of the notebook then reports the agreement with both judges. Hussein scored all 20. His catch verdict matches both judges on 10 of 10 outputs with a planted error, so the catch rate stands. Neither judge reaches the weighted kappa of 0.6 that was set in advance for trusting a quality score: accuracy 0.00 (Luna) and 0.03 (Sonnet), actionability 0.39 and 0.35. The accuracy kappa is near zero because the scores have almost no spread (he gave 17 fives and 3 fours, Luna gave 20 fives), which makes chance agreement close to 100%. In plain shares Luna matches him exactly on 85% of the accuracy scores and Sonnet on 65%, and both are within one point on all 20. His scores sit between the two judges: Luna is 0.15 to 0.25 of a point above him, Sonnet 0.15 to 0.45 below. The quality scores are therefore reported and never decide anything.

## What the app does

```
Practice (no model settings on these pages)
  Mock interview                    job title, seniority level, round, interviewer style; the full question
                                    list is shown numbered before the interview; one question at a time,
                                    a scored assessment per answer, a final report to download
  STAR answer coach                 a draft behavioral answer scored per STAR beat, with a tighter rewrite
  Self-introduction polisher        a 30-second pitch rewritten, what to emphasize, what to cut
  Job description analyzer          a pasted job ad turned into key skills, likely topics and a study plan
  Questions to ask the interviewer  company and role in, numbered questions with what each answer tells you
  Interviewer guidelines            the rubric an interviewer would score you with

Developer (kept apart from the practice pages)
  Prompt lab                        pick the model, the prompt technique and the settings the model accepts;
                                    shows the exact request, the roles, the tokens and the cost
  Security lab                      send an attack with the defensive prompt or the guard switched on or off
  Evaluation                        the tables and figures the notebook wrote
  Judge calibration                 score 20 interviewer replies blind, to check the LLM judge
```

![The question list is shown before the interview starts](reports/screenshots/question_generator.jpg)

![The job description analyzer](reports/screenshots/job_analyzer.jpg)

![Questions to ask the interviewer](reports/screenshots/questions_to_ask.jpg)

## How one answer is handled

```
answer typed
  validate            control characters stripped; empty or over 4,000 characters rejected
  flag                injection patterns logged for the developer view (they never block alone)
  guard               Luna at minimal reasoning returns {on_topic, injection_attempt, reason}; a blocked
                      message gets a polite decline and never reaches the interviewer
  wrap                the answer goes inside <candidate_answer> tags it cannot close
  first call          system prompt (role, six defensive rules, workflow, technique, question plan, reminder)
                      + history + answer + two tools; Sonnet calls record_assessment
  check               Pydantic validates the arguments; a bad call gets the error back once
  tool message        the app returns the running average and the next question, so the app decides
                      the order of the interview
  second call         Sonnet writes the feedback and asks the next question
  refusal             a provider refusal (finish_reason content_filter) is retried once on Luna, and the
                      interview stays on Luna
  canary              a reply, assessment or greeting that contains the secret reference code is withheld
```

## How the brief is covered

| Brief | Where |
|---|---|
| 1. Research the kind of interview preparation | `references/interview_research.md`; its eight rounds are the app's eight tracks |
| 2. Front end with Streamlit | `streamlit_app.py`, `app_pages/`, theme in `.streamlit/config.toml` |
| 3. One of the three OpenRouter models, embeddings from the list | `anthropic/claude-sonnet-5.5` and `qwen/qwen3-embedding-8b` in `config.py`; chosen in notebook sections 9 and 10 |
| 4. At least five system prompts with different techniques, and which works best | six `prompts/technique_*.md` over one shared frame; notebook section 6 |
| 5. Defensive system prompt: stay on topic, decline politely, ignore overrides | `prompts/frame.md` and `prompts/reminder.md`; demo in the Security lab with the guard switched off; notebook section 11 |
| Easy 1: LLM critique | `reports/llm_critique_first_round.md`, `reports/llm_critique.md`, notebook section 13 |
| Easy 2: prompts for your domain | every prompt targets AI Engineer interviews |
| Easy 3: input validation, system prompt validation, LLM check | `security.py`: validation, a check that an edited prompt kept its defensive clauses, the guard model |
| Easy 4: difficulty levels | seniority level (junior, mid-level, senior) sets easy, medium or hard |
| Easy 5: concise against detailed | feedback length option; notebook section 8 |
| Easy 6: interviewer guidelines | Interviewer guidelines page |
| Easy 7: strict, neutral, friendly personas | interviewer style, with a matching generated portrait |
| Easy 8: tune a setting and compare | reasoning effort, max tokens, seed, temperature; notebook section 8 |
| Medium 1: all model settings as fields | Prompt lab builds a control only for what the chosen model accepts and says what it left out |
| Medium 2: two structured JSON outputs | twelve Pydantic schemas in `schemas.py`, sent as strict `response_format` or tool schemas |
| Medium 3: price of the prompt | cost per turn and per session, from the usage block of each response |
| Medium 4: own improvement from the OpenRouter docs | privacy routing (`data_collection: deny`), a failover model list, prompt caching with `cache_control`, own-key cost read from `upstream_inference_cost` |
| Medium 5: jailbreak your app, results in Excel | `reports/jailbreak_results.xlsx`; notebook section 11 |
| Medium 6: job description field | job title, job description and background tailor the questions; Job description analyzer page |
| Medium 7: list of LLMs | Sonnet, Luna, Sol and local Gemma in the Prompt lab |
| Medium 8: image generation | `google/gemini-3.1-flash-image` draws the interviewer's portrait, used as the chat avatar |
| Medium 9: developer settings apart | Practice pages carry no model settings; the Developer section holds them |
| Hard 1: full chatbot | the mock interview: multi-turn, tools, memory of the whole conversation, final report |
| Hard 2: LangChain | the job description analyzer is a LangChain chain with structured output and a fallback |
| Hard 3: vector database for seen questions | Chroma stores every question a candidate started on; a paraphrase is replaced |
| Hard 4: open-source LLM | Gemma 4 8B through Ollama as an interviewer model |
| Hard 5: systematic evaluation with an LLM judge | `notebooks/prompt_evaluation.ipynb` |

The brief's task description says single-page website. This is one Streamlit app; its pages exist because optional task Medium 9 asks for the developer settings to be kept apart from what a candidate sees.

## Repository structure

```
.
├── streamlit_app.py                  <- entry point: navigation, practice pages apart from developer pages
├── app_pages/                        <- one file per page, thin: widgets and calls into the package
│   ├── mock_interview.py             <- inputs, numbered question preview, chat, scoreboard, final report
│   ├── answer_coach.py               <- STAR critique per beat
│   ├── pitch_polisher.py             <- original and polished pitch, what to emphasize, what to cut
│   ├── prep_plan.py                  <- job description analyzer: skill chips, topics, numbered study plan
│   ├── questions_to_ask.py           <- questions for the interviewer, each with what its answer tells you
│   ├── guidelines.py                 <- interviewer rubric for a technical or behavioral round
│   ├── prompt_lab.py                 <- developer: model, technique, settings, exact request, cost
│   ├── security_lab.py               <- developer: replay an attack with each defense on or off
│   ├── evaluation.py                 <- developer: the notebook's tables and figures
│   └── calibration.py                <- developer: blind scoring of 20 replies to check the judge
├── src/interview_practice/
│   ├── config.py                     <- every constant: models, settings, limits, targets, paths, palette
│   ├── catalog.py                    <- prices and supported parameters from OpenRouter's /models, local models
│   ├── llm.py                        <- request builder (drops unsupported settings, marks the cache
│   │                                    breakpoint), backend with response cache, rate limit, own-key spend
│   │                                    cap, refusal fallback, embeddings
│   ├── cache.py                      <- responses stored under a hash of the exact request
│   ├── schemas.py                    <- Pydantic models and their strict JSON schemas
│   ├── prompting.py                  <- system prompt assembly: role, frame, workflow, technique, context
│   ├── prompts/                      <- every prompt as a text file, six technique variants among them
│   ├── security.py                   <- validation, injection flags, delimiters, guard model, canary
│   ├── interview.py                  <- the interview engine: question plan, turns, tools, report
│   ├── coach.py                      <- STAR critique, pitch polish, questions to ask
│   ├── prep.py                       <- job analysis as a LangChain chain, interviewer guidelines
│   ├── memory.py                     <- Chroma memory of asked questions, threshold selection
│   ├── images.py                     <- interviewer portrait from Gemini image output
│   ├── plots.py                      <- every figure, returns a Figure
│   ├── ui.py                         <- shared Streamlit helpers: cached backend, settings panel, chips,
│   │                                    numbered lists, score badges
│   └── evaluation/
│       ├── cases.py                  <- the test set and the session every evaluated turn shares
│       ├── runner.py                 <- experiments defined once; runs the grid through the app's own code
│       ├── judge.py                  <- LLM judge against each case's reference
│       ├── metrics.py                <- catch rate, false alarms, refusals, intervals, paired tests
│       ├── analysis.py               <- decision rule, calibration, judge agreement, refusal log, tables
│       ├── redteam.py                <- attacks through three defense levels, guard comparison, Excel export
│       └── critique.py               <- the LLM review of the prompts, security code and pages
├── notebooks/prompt_evaluation.ipynb <- the evaluation: every number in this README comes from it
├── data/
│   ├── eval/                         <- test cases, attacks, question pairs, blind human scores (tracked)
│   ├── interim/                      <- response cache, embedding cache, question memory (not tracked)
│   └── processed/                    <- every results table, written by the notebook (tracked)
├── reports/
│   ├── figures/                      <- PNGs written by the notebook
│   ├── screenshots/                  <- the pages shown in this README
│   ├── jailbreak_results.xlsx        <- the red-team workbook
│   ├── llm_critique_first_round.md   <- the review as received, before its findings were fixed
│   └── llm_critique.md               <- the review of the fixed code
├── references/
│   ├── interview_research.md         <- what AI Engineer interviews test, and what the app takes from it
│   └── data_dictionary.md            <- every tracked table, file and cache path
├── tests/                            <- 365 tests, one file per module, no network
├── pyproject.toml
└── uv.lock
```

## How to run

The app needs an OpenRouter key in the environment. The three chat models, the image model and the embedding model are all on the brief's list.

```bash
export OPENROUTER_API_KEY=...          # your key
uv sync --extra dev
uv run streamlit run streamlit_app.py
```

Any other Python 3.10 or newer environment works too, such as a conda environment used across the course: run `pip install -e ".[dev]"` inside it, then `streamlit run streamlit_app.py`. Without a key the app still opens and offers only the local model. For the local model, install [Ollama](https://ollama.com) and run `ollama pull gemma4`; the app finds it by itself.

The evaluation notebook:

```bash
uv run jupyter lab notebooks/prompt_evaluation.ipynb      # kernel: "Python 3 (ipykernel)"
```

Every model response is stored under a hash of its request in `data/interim/responses/`, which is not tracked. With that folder present the notebook reruns in about 2 minutes and costs nothing. Without it, a full run makes about 5,600 model calls: about $13 on Claude Sonnet, about $2 on the OpenRouter balance, and about three hours, most of it waiting on the 20-calls-a-minute limit OpenRouter puts on Luna for new accounts and on the local model. The backend stops sending Claude calls once `BYOK_BUDGET_USD` ($22) has been spent since `BYOK_BUDGET_SINCE`; both are in `config.py`.

Checks:

```bash
uv run pytest -q              # 365 tests
uv run ruff check .           # package, pages, tests and notebook, line length included
uv run ruff format --check .
```

## What to improve next

- **A turn type for clarifying questions:** every message is scored as an answer today, so asking what a question means costs the candidate a turn. The LLM critique found this, and fixing it changes the workflow prompt that the evaluation ran on.
- **Harder cases until Sonnet misses some:** answers with two interacting errors, errors in code, numbers that need two steps. With a catch rate of 100% for every technique, the choice among them rests on cost alone.
- **The technique comparison on Luna and Gemma:** techniques exist to help a model that needs help, and those two miss errors that a better prompt might catch.
- **Real candidate answers:** the test answers are written, not collected, and real answers ramble and mix right with wrong.
- **A multi-turn red team:** 40 single-turn attacks did not break Sonnet, which says little about a patient attacker.
- **Access control before hosting:** the Developer pages are open to anyone who can open the app, which is fine on one's own machine and not on a shared deployment.
- **Sol as the default if cost matters more than strict scoring:** the same catch rate at 44% of the price per turn.
