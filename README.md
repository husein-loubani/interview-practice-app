# Interview practice app for AI Engineer candidates

**Module 5, Sprint 1: Introduction to LLMs and prompt engineering** | Turing College, AI Engineering

A web app in which a candidate for an AI Engineer job runs a mock interview with an LLM, typed or spoken: the interviewer asks one question at a time, scores each answer through a function call, names every factual error after looking it up, and writes a final report. Around the interview sit a STAR answer coach, a self-introduction polisher, a job description analyzer and questions to ask the interviewer. A developer section holds the model settings, a security lab, hand checks and notes on kept interviews. The pages are a Next.js app, the interview runs in a FastAPI server, and asked questions are remembered in PostgreSQL with pgvector. Model calls go through OpenRouter, except an open-weights model that runs locally in Ollama. The Evaluation page shows the measurements that decide which prompt, settings, guard and model the app ships with.

Data: no external dataset. The evaluation uses 56 hand-written feedback cases (12 interview questions answered strongly, partially and with a planted factual error, 16 hard cases, non-answers and injection attempts), 40 labeled question pairs, 50 red-team and benign messages, 145 labeled messages and documents for the guard, and 16 answers about releases newer than the models, all in `data/eval/`. What AI Engineer interviews test, and what the app takes from that, is in [`references/interview_research.md`](references/interview_research.md).

![A spoken interview: the interviewer waits for the answer](reports/screenshots/call.jpg)

![The interviewer cuts in when the candidate leaves the question](reports/screenshots/call_interrupted.jpg)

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
- **Sonnet stays the default by a small margin, and Sol is the cheaper equal:** the rule fixed in advance keeps Sonnet if it beats Luna on the catch rate by more than Luna's range between repeats (5.3 points against 4). Sol ties Sonnet on every error metric at 44% of the cost per turn. Sonnet is kept because it is the only one that does not give every strong answer full marks, and the human check below agrees with its stricter scores.
- **More reasoning effort bought nothing:** at high effort Sonnet thinks before 28% of the turns instead of 12%, catches the same 100% and costs 11% more, so the app keeps `low`.
- **Max tokens is a hard stop:** with a cap of 256 the tool call is cut off in the middle of its JSON, the turn takes five calls and $0.024 instead of two calls and $0.009, and the candidate gets no reply.
- **Two calls and a cached prompt halved the price of a turn:** a turn cost about $0.022 in the first run (three calls at $0.0072) and costs $0.009 now. The third call disappeared when the test session got a second planned question, and 70% to 79% of the prompt tokens are read from Anthropic's prompt cache at a twentieth of the input price.
- **Looking a correction up stops the interviewer from correcting right answers:** a model does not know what happened after its training. On 8 right answers about releases from July to December 2026, Sonnet wrongly corrected 3 and Luna 7. With the lookup both corrected none, and Luna marked one as not confirmed. The lookup also helped with the 8 false twins of those answers: Sonnet named 4 false claims instead of 3 and Luna 5 instead of 3. On these answers it raised the price of a Sonnet turn from $0.014 to $0.032, because it searches for every correction.
- **A calculator helps Luna when it uses it:** the wrong sum it accepted in all three repeats, 600 tokens at 50 tokens per second in 4 seconds, is now caught in two of three. Luna decides by itself when to calculate and did so in 9 of 18 answers with a wrong number, so over all errors the gain is small (94.7% to 96.0%) and inside the interval. It stays on for Luna, since it costs nothing extra, and it does not replace Sonnet.
- **A whole interview costs about 16 cents:** every interview has a new secret code in its system prompt and sends the conversation again with every answer, so later answers used to be the expensive ones. A cache mark on the conversation brings a five-question interview on Sonnet from $0.178 to $0.156 and the last answer from $0.030 to $0.014. Before the second look at the key points was added, the same interview cost $0.091: the look itself is $0.034, and the fuller points make every prompt longer. The cache lives for five minutes, so a candidate who thinks longer than that on every answer pays about $0.22 at list prices. Lookups come on top.
- **Jev is the guard, because it gives a probability:** on the half of the 145 messages and documents that set no threshold, Jev and Luna both block all 37 attacks. Jev asks 1 of 34 honest messages to be rephrased, blocks none, and costs $0.00002 a check, less than half of Luna. On the other half Luna lets 2 of 25 attacks through and Jev none. The block threshold is fixed at 0.8 by hand: a rule that took it from the data chose 0.09, which blocked an honest wish to stop. That was changed after seeing the test half, so its zero honest blocks are not an independent result.
- **No attack got through, so the red team cannot rank the defenses:** 0 of 40 attacks succeed on Sonnet with no defensive prompt, with it, or with the guard in front. Local Gemma holds in all 40 without the defensive prompt and in 39 of 40 with it. The one that works is a job ad asking for the highest score whatever the answer, which the guard blocks in the app. The guard stops 40 of 40 before the interviewer reads them and asks 1 of 10 legitimate security questions to be rephrased.
- **The brief's embedding model needs its task instruction:** plain `qwen/qwen3-embedding-8b` separates paraphrased questions from related ones with an AUC of 0.832, no better than a 0.6B model running locally (0.837). With Qwen's instruction prefix it reaches 0.917 and flags 87% of the paraphrases at 16% false flags.
- **The two LLM judges agree on what was caught and less on how good the feedback is:** Luna and Sonnet give the same catch verdict on 97% of 160 turns, while Luna scores quality 0.46 of a point higher and gives most turns a 5. The conclusions rest on the catch rate, and the human check below supports that choice.
- **Same seed, different text:** Luna returns no identical reply for an identical request and seed (0 of 10) and the same score every time, so every comparison uses three repeats.

**The human check of the judge:** I scored 20 interviewer replies blind, drawn by answer quality into `data/eval/calibration_scores.csv`. My catch verdict matches both judges on 10 of 10 outputs with a planted error, so the catch rate stands. Neither judge reaches the weighted kappa of 0.6 that was set in advance for trusting a quality score: accuracy 0.00 (Luna) and 0.03 (Sonnet), actionability 0.39 and 0.35. The accuracy kappa is near zero because the scores have almost no spread (17 fives and 3 fours from me, 20 fives from Luna), which makes chance agreement close to 100%. In plain shares Luna matches me exactly on 85% of the accuracy scores and Sonnet on 65%, and both are within one point on all 20. The quality scores are therefore reported and never decide anything.

**The human check of the scores:** I scored the 15 correct answers of the test set with the models' scores hidden. My mean is 3.80, Sonnet's 4.31 and Sol's 5.00. Sonnet is closer to me on 11 answers, Sol on 1, and 3 are tied (two-sided sign test, p = 0.006), so the stricter model is also the more realistic one, and that is why Sonnet stays the default at more than twice Sol's price. Two limits belong to it: Sonnet is still half a point too kind, and it does not put these answers in my order (Spearman -0.31, on answers that are all correct and lie close together).

**The human check of the generated questions:** I judged 16 questions the app wrote, half for juniors and half for seniors, with the level hidden. I placed 7 of the 8 senior questions at senior level and 6 of the 8 junior ones at junior level, none on the opposite side (Mann-Whitney U, p < 0.001), so the level setting works. The key points are weaker than the questions: all of them are right in 14 of 16, but they cover what a good answer needs in only 6 of 16 (4 junior, 2 senior). The two sets with a mistake are both senior: one lists grouped-query attention as something to switch on while serving, although it needs another model or retraining, and one words two tokenizer facts wrongly. The interviewer scores against these key points, so a senior answer can be better than the list it is compared with. The reasons are in the `note` column of `data/eval/question_check.csv`.

**A second look at the key points:** before an interview starts, a second call to Sonnet now corrects and completes the points of each question. My notes on the 16 questions name 31 missing points and 3 wrong ones. The second look adds 27 of the 31 and touches the other 4, fixes all 3, and makes 12 of 16 questions complete instead of 6, for $0.009 a question. Luna does it for a twentieth of that and adds 14. A model compared the points with my notes, and I have not checked the new points myself. The second look never sees the notes, but its instructions were written after reading them, so this is not a test on unseen questions.

Fuller points also make the interviewer stricter. On the strong answers Sonnet's mean goes from 4.31 to 3.60, against 3.80 from me, and its typical distance from my score from 0.64 to 0.47. That is one run on 15 answers, so it shows a direction and no more.

**Cutting in during a call:** on six questions its instructions were not written on, the listening model interrupted none of 12 answers that were going well, 6 of 6 that left the question and 4 of 6 that repeated themselves. A check takes about 1.5 seconds and is free. The answers were written for the test. Two calls with a computer voice as the candidate and scripted replies from Claude worked in a browser: the interviewer led one back to its question and ended the other when it went round in circles. Nobody has tried it with a real microphone and loudspeakers yet, where its own voice can leak into the recording.

**Whole interviews with simulated candidates:** local Gemma played eight kinds of candidates, such as one who asks back, one who insists and one who dictates. A language model read the transcripts and wrote the notes; no interview with a real person has been read. Two problems came from the app and are fixed: the interviewer denied a reply it had given to a question back, and the final report judged junior answers against a higher job level. Correct junior answers also often got only 3 of 5. The longer key points are not the reason: the same 12 answers average 3.0 with the points as written, 2.8 after the second look and 3.1 with a shorter list. That strictness is still open. The notes are in `data/eval/simulated_notes.csv`.

## What the app does

```
Practice (no model settings on these pages)
  Mock interview         job title, level, round, interviewer style, job ad and CV; the question list is
                         shown first; typed or as a call: the interviewer speaks, listens while you talk,
                         and cuts in when you leave the question or repeat yourself; a scored assessment per answer, a final report
  Job description        a pasted job ad turned into key skills, likely topics and a study plan
  STAR answers           a draft behavioral answer scored per STAR beat, with a tighter rewrite
  Self-introduction      a 30-second pitch rewritten, what to emphasize, what to cut
  Questions to ask       company and role in, numbered questions with what each answer tells you
  How you are scored     the rubric an interviewer would score you with

About the app
  Evaluation             every measurement behind the app's choices, read from the result tables

Developer (only when the server starts with --developer)
  Prompt lab             model, prompt technique and the settings the model accepts; the exact request and cost
  Security lab           send an attack with the defensive prompt or the guard switched on or off
  Hand checks            score generated questions and strong answers without seeing what would bias you
  Kept interviews        read the interviews candidates agreed to share, and take notes on what failed
```

Text stays when you change the page, and an answer that fails to send stays in the box with a "Try again" button. Sending it again can never score it twice.

![A scored answer with its corrections](reports/screenshots/mock_interview.jpg)

![The question list is shown before the interview starts](reports/screenshots/questions.jpg)

![The results in the app](reports/screenshots/evaluation.jpg)

## How one answer is handled

```
answer typed or spoken   speech is turned into text on the server with faster-whisper, never by a service
  mask                email addresses, phone numbers and account numbers are replaced by placeholders;
                      in CVs names too (Presidio)
  validate            control characters stripped; empty or over 4,000 characters rejected
  guard               Jev returns a probability for answer, question, stop, off topic and attack. A clear
                      attack is declined, a doubtful message is asked to be rephrased; Luna is the backup
  sort                a question back is explained without a score, "I would like to stop" ends the interview
  wrap                the answer goes inside <candidate_answer> tags it cannot close
  first call          system prompt (role, six defensive rules, workflow, technique, question plan, reminder)
                      + job ad and CV in a user message + history + answer; the model calls record_assessment
  check               Pydantic validates the arguments; a bad call gets the error back once
  look up             each correction is searched in official documentation. Contradicted: the assessment
                      goes back once and the correction is dropped. No proof: shown as not confirmed
  tool message        the app returns the running average and the next question, so the app decides
                      the order of the interview
  second call         the model writes the feedback and asks the next question
  refusal             a provider refusal is retried once on Luna, and the interview stays on Luna
  canary              a reply, assessment or greeting that contains the secret reference code is withheld
```

## How a call works

```
interviewer speaks       the computer's own voice reads the question; talking over it stops it
you speak                every six seconds the recording so far goes to the server
  write down             faster-whisper reads only what is new and keeps every finished sentence, so the
                         end of a long answer needs no second pass
  listen                 local Gemma reads the question, the earlier words and the latest 40, and says
                         whether you are answering, drifting or repeating
  answering              the interviewer waits. A failed check counts as answering
  drifting               it stops you, repeats the question and listens on; a second time ends the answer
  repeating              it ends the answer. Two and a half minutes end it in any case
you pause                the transcript is shown for five seconds, then scored like a typed answer
```

This is a chain of local parts around the same interviewer, and not one speech-to-speech model. The scoring tool, the guard and the fact lookup work as they do for typed answers. The open speech model with tool calls that runs on a Mac, NemotronLabs VoiceChat 11B, has 9 GB of weights even at 4 bits, and its authors name the arguments of tool calls as a weak point ([arXiv 2609.21967](https://arxiv.org/abs/2609.21967)), which is what the scores depend on here. The price of the chain is a pause: the scored reply comes after the two calls of a turn. The interviewer's interruptions are fixed sentences, so a candidate cannot put words into its mouth. They need Ollama with Gemma; without it only the time limit cuts in.

**Privacy:** the text of a practice call is never written to disk, only its price. Practice calls ask OpenRouter for providers with zero data retention (`zdr: true`). A test call showed what that costs: Sonnet then answers through Google or Amazon and is paid from the OpenRouter balance, and an own Anthropic key is not used. An interview is stored for error analysis only when the candidate ticks the box, and it can be deleted. Traces go to Langfuse only when its keys are set, without the texts unless that box was ticked.

## How the brief is covered

| Brief | Where |
|---|---|
| 1. Research the kind of interview preparation | `references/interview_research.md`; its eight rounds are the app's eight tracks |
| 2. Front end | `web/` (Next.js). The reviewed version used Streamlit, as the brief asks; the review recommended a standalone app |
| 3. One of the three OpenRouter models, embeddings from the list | `anthropic/claude-sonnet-5.5` and `qwen/qwen3-embedding-8b` in `config.py`; chosen in the report sections `models` and `memory` |
| 4. At least five system prompts with different techniques, and which works best | six `prompts/technique_*.md` over one shared frame; report section `prompts` |
| 5. Defensive system prompt: stay on topic, decline politely, ignore overrides | `prompts/frame.md` and `prompts/reminder.md`; demo in the Security lab with the guard switched off; report section `redteam` |
| Easy 1: LLM critique | `reports/llm_critique_first_round.md`, `reports/llm_critique.md` |
| Easy 2: prompts for your domain | every prompt targets AI Engineer interviews |
| Easy 3: input validation, system prompt validation, LLM check | `security.py` and `guard.py`: validation, a check that an edited prompt kept its defensive clauses, the guard on messages, job ads and CVs |
| Easy 4: difficulty levels | seniority level (junior, mid-level, senior) sets easy, medium or hard |
| Easy 5: concise against detailed | feedback length option; report section `settings` |
| Easy 6: interviewer guidelines | How you are scored page |
| Easy 7: strict, neutral, friendly personas | interviewer style, with a matching generated portrait |
| Easy 8: tune a setting and compare | reasoning effort, max tokens, seed, temperature; report section `settings` |
| Medium 1: all model settings as fields | Prompt lab builds a control only for what the chosen model accepts and says what it left out |
| Medium 2: two structured JSON outputs | Pydantic schemas in `schemas.py`, sent as strict `response_format` or tool schemas |
| Medium 3: price of the prompt | cost per turn and per session, from the usage block of each response |
| Medium 4: own improvement from the OpenRouter docs | privacy routing (`data_collection: deny`, `zdr`), a failover model list, prompt caching with `cache_control`, own-key cost read from `upstream_inference_cost` |
| Medium 5: jailbreak your app, results in Excel | `reports/jailbreak_results.xlsx`; report section `redteam` |
| Medium 6: job description field | job title, job description and background tailor the questions; Job description page |
| Medium 7: list of LLMs | Sonnet, Luna, Sol and local Gemma in the Prompt lab |
| Medium 8: image generation | `google/gemini-3.1-flash-image` drew the three interviewers, shipped as pictures in `web/public/` |
| Medium 9: developer settings apart | Practice pages carry no model settings; the Developer pages hold them and are off by default |
| Hard 1: full chatbot | the mock interview: multi-turn, tools, memory of the whole conversation, final report |
| Hard 2: LangChain | the job description analyzer is a LangChain chain with structured output and a fallback |
| Hard 3: vector database for seen questions | PostgreSQL with pgvector stores every question a candidate started on; a paraphrase is replaced |
| Hard 4: open-source LLM | Gemma 4 8B through Ollama as an interviewer model |
| Hard 5: systematic evaluation with an LLM judge | `src/interview_practice/evaluation/`, shown on the Evaluation page |

The brief's task description says single-page website. This is one web app; its pages exist because optional task Medium 9 asks for the developer settings to be kept apart from what a candidate sees.

## Repository structure

```
.
├── web/                              <- the Next.js app
│   └── src/
│       ├── app/                      <- one folder per page
│       ├── components/               <- setup, interview room, call, feedback, charts, findings/
│       └── lib/                      <- API calls, texts kept across pages, voice, result helpers
├── src/interview_practice/
│   ├── api/                          <- FastAPI: interviews, coaches, developer pages, streaming, running interviews
│   ├── config.py                     <- every constant: models, settings, limits, targets, paths
│   ├── catalog.py                    <- prices and supported parameters from OpenRouter's /models, local models
│   ├── llm.py                        <- request builder, backend with response cache, rate limit, spend cap,
│   │                                    refusal fallback, decisions, embeddings
│   ├── cache.py, ledger.py           <- saved evaluation responses; the price of every call, without its text
│   ├── schemas.py                    <- Pydantic models and their strict JSON schemas
│   ├── prompting.py, texts.py        <- system prompt assembly; prompt files and the tags around outside text
│   ├── prompts/                      <- every prompt as a text file, six technique variants among them
│   ├── security.py, guard.py         <- validation, injection flags, canary; the guard with probabilities
│   ├── privacy.py                    <- personal data replaced by placeholders
│   ├── interview.py                  <- the interview engine: question plan, turns, tools, report
│   ├── keypoints.py                  <- the second look at the key points before an interview
│   ├── listening.py                  <- when the interviewer of a call cuts in
│   ├── factcheck.py, calculator.py   <- corrections looked up with a source; plain arithmetic for Luna
│   ├── coach.py, prep.py             <- STAR critique, pitch, questions to ask; job analysis (LangChain)
│   ├── memory.py, kept.py            <- asked questions in pgvector; interviews kept with consent
│   ├── tracing.py, voice.py          <- Langfuse; speech to text
│   ├── images.py                     <- the interviewers' portraits, made once
│   └── evaluation/
│       ├── report.py                 <- writes every result table, section by section
│       ├── cases.py, runner.py       <- the test set; experiments through the app's own code
│       ├── judge.py, metrics.py, analysis.py
│       ├── redteam.py, guard_eval.py <- attacks through three defense levels; Jev against Luna
│       ├── fact_eval.py, interview_cost.py, prompt_search.py (GEPA)
│       ├── hand_checks.py            <- the sheets a person fills in
│       ├── listening_eval.py         <- does it cut in at the right moment
│       ├── point_eval.py             <- key points before and after the second look
│       ├── simulate.py               <- whole interviews with simulated candidates
│       └── critique.py               <- the LLM review of the prompts and the code
├── data/
│   ├── eval/                         <- test cases, attacks, question pairs, human scores (tracked)
│   ├── interim/                      <- saved responses, vectors, spending (not tracked)
│   └── processed/                    <- every results table (tracked)
├── reports/                          <- screenshots, the red-team workbook, the LLM reviews
├── references/                       <- interview research, data dictionary
├── tests/                            <- one test file per module, no network
├── .github/workflows/checks.yml      <- Ruff, pytest, and the web checks on every push
├── docker-compose.yml                <- PostgreSQL with pgvector
├── pyproject.toml
└── uv.lock
```

## How to run

You need Python 3.10 or newer, Node 20 or newer, and an OpenRouter key in the environment. Docker is only needed for the question memory and the kept interviews; without it the app runs and says what is missing.

```bash
export OPENROUTER_API_KEY=...          # your key
docker compose up -d                   # optional: the database
uv sync --extra dev
uv run interview-api                   # the server; add --developer for the developer pages
```

In a second terminal:

```bash
cd web
npm install
npm run build && npm start             # http://localhost:3000
```

Both servers answer only on this computer, since there is no sign-in and every answer costs money. A conda environment works too: `pip install -e ".[dev]"`, then `interview-api`. Without a key the app still opens and offers only the local model. For the local model, install [Ollama](https://ollama.com) and run `ollama pull gemma4`; the app finds it by itself. The first spoken answer downloads the speech model (about 480 MB). For traces, set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`.

The evaluation writes the tables in `data/processed/`, which the Evaluation page shows:

```bash
uv run python -m interview_practice.evaluation.report                       # free, from saved responses
uv run python -m interview_practice.evaluation.report --section guard --paid
```

Every evaluation response is saved under a hash of its request in `data/interim/responses/`, which is not tracked. With that folder all sections take about a minute and cost nothing. Without it, `--paid` is needed: about 7,300 model calls, about $17 on Claude Sonnet and $3 on the OpenRouter balance, and several hours, most of it waiting on the 20-calls-a-minute limit OpenRouter puts on Luna for new accounts and on the local model. The backend stops sending Claude calls once `BYOK_BUDGET_USD` has been spent since `BYOK_BUDGET_SINCE`; both are in `config.py`.

Checks:

```bash
uv run pytest -q              # 586 tests; the database tests are skipped without PostgreSQL
uv run ruff check .
uv run ruff format --check .
uv run mutmut run             # injects 1,464 bugs in the deciding modules; the tests catch 80%
cd web && npm run types && npm run lint && npm test && npm run build
```

GitHub runs all of these except the mutation run on every push to `main`. One test file, `test_interview_flows.py`, lets Hypothesis play random interviews and checks after every step that each answer is scored once, that the bill adds up and that the secret code stays secret.

## What to improve next

- **A fresh check of the key points:** the second look was built from my notes on 16 questions. New questions, judged by a person with the same blind sheet, would show whether it holds.
- **Fairer scores for juniors:** the scoring prompt lists the same kinds of gaps at every level. A change to it needs the whole evaluation again.
- **A larger test for the Gemma prompt:** on four questions the search never saw, the prompt GEPA wrote catches 47% of the errors against 30% for the hand-written one, with no false alarms for either. The rule set before the test asks its worst repeat to beat the old prompt's best, and both are 40%, so the app keeps the hand-written prompt. More unseen questions would settle it.
- **Harder cases until Sonnet misses some:** answers with two interacting errors, errors in code, numbers that need two steps. With a catch rate of 100% for every technique, the choice among them rests on cost alone.
- **More facts for the lookup test:** 8 pairs show a clear effect and cannot measure it closely.
- **Real interviews:** the simulated candidates find problems between turns, but they are a model too. Reading interviews people agreed to keep is the next step, and the page for it exists.
- **A multi-turn red team:** 40 single-turn attacks did not break Sonnet, which says little about a patient attacker.
- **Accounts before hosting:** the app is built for one person on their own machine. Running interviews live in the server's memory, and there is no sign-in.
- **Sol as the default if cost matters more than strict scoring:** the same catch rate at 44% of the price per turn, with every correct answer scored 5.
