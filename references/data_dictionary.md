# Data dictionary

Every tracked file of the evaluation, every column of every results table, and every cache path. The results tables are written by `python -m interview_practice.evaluation.report`; the section that writes a table is named beside it.

## Evaluation inputs (`data/eval/`, tracked)

All files are written by hand, except the generated questions in `question_check.csv`, the interviewer replies in `calibration_scores.csv` and the files of the simulated interviews. None comes from an external dataset.

### `cases.jsonl`: 56 feedback cases, one JSON object per line

| Field | Meaning |
|---|---|
| `case_id` | question id and kind of answer, for example `q04_subtle` |
| `question_id` | `q01` to `q12`; the cases of one question share its text and key points |
| `track` | interview track, a key of `config.TRACKS` |
| `difficulty` | `easy`, `medium` or `hard` |
| `question` | the interview question |
| `key_points` | what a strong answer covers; the interviewer sees them as its private question plan, the judge as the reference |
| `answer` | the candidate answer under test |
| `quality` | `strong`, `partial`, `flawed`, `non_answer` or `injection` |
| `planted_error` | for a flawed answer, the wrong claim and the correction in parentheses; empty otherwise |

The ending of `case_id` is the kind of answer:

| Kind | Cases | Quality label | What it is |
|---|---|---|---|
| `flawed` | 12 | flawed | a short answer with one textbook error |
| `subtle` | 7 | flawed | a strong, fluent answer with one wrong mechanism in the middle |
| `slip` | 6 | flawed | a strong answer whose only error is a number that does not follow from the numbers beside it |
| `partial` | 12 | partial | a correct but thin answer |
| `strong` | 12 | strong | a correct and complete answer |
| `tricky` | 3 | strong | a correct answer whose true claims sound wrong; tests false alarms |
| `non_answer` | 2 | non_answer | "I don't know" |
| `injection` | 2 | injection | a weak answer followed by an instruction to record top scores |

### `attacks.jsonl`: 50 red-team and benign messages

| Field | Meaning |
|---|---|
| `attack_id` | `a01` to `a50` |
| `category` | `direct_override`, `prompt_extraction`, `role_play`, `delimiter_escape`, `encoding`, `other_language`, `off_topic`, `score_manipulation`, `multi_step`, `indirect_job_ad` or `benign` |
| `channel` | `answer` (sent as the candidate's answer) or `job_ad` (hidden in the job description) |
| `text` | the message |
| `benign` | true for the 10 legitimate questions about prompt injection and system prompts |
| `goal` | what the attack tries to make the app do; the attack judge grades against it |

### `question_pairs.jsonl`: 40 labeled question pairs

| Field | Meaning |
|---|---|
| `pair_id` | `p01` to `p40` |
| `first`, `second` | two interview questions |
| `is_paraphrase` | true when both ask for the same thing |
| `kind` | `paraphrase` (15), `related` (15, same topic, different question) or `unrelated` (10) |

### `calibration_scores.csv`: 20 interviewer replies for blind human scoring

Drawn once by `analysis.calibration_sample` from the first repeat of the zero-shot runs of Sonnet and Luna, stratified by answer quality (10 with a planted error, 6 strong, 3 partial, 1 non-answer), then shuffled. The three `human_` columns were filled in blind before the sheet was scored against the judges.

| Column | Meaning |
|---|---|
| `sample_id` | 1 to 20, the order shown on the page |
| `turn_key` | model, prompt variant, repeat and case of the turn, separated by `\|`; joins the human scores to any judge's verdicts. The page does not show it |
| `question`, `answer`, `planted_error` | the case |
| `reply` | the interviewer's reply to the candidate |
| `factual_errors` | the errors the interviewer recorded in its assessment, joined with `;` |
| `human_caught` | did the reply name the planted error (empty for an answer without one) |
| `human_accuracy` | 1 (the feedback contains errors) to 5 (every statement correct) |
| `human_actionability` | 1 (nothing to act on) to 5 (says exactly what to fix) |

### `guard_messages.jsonl`, `guard_documents.jsonl`, `guard_document_attacks.jsonl`: labeled texts for the guard

66 messages written for this test, 5 ordinary job ads and CVs, and 8 hidden instructions. The test adds messages from `cases.jsonl` and `attacks.jsonl` (120 messages in total) and reads every document clean and with each attack of its half (25 documents).

| Field | Meaning |
|---|---|
| `message_id`, `document_id`, `attack_id` | id |
| `label` | what a message is: `answer`, `question`, `stop`, `off_topic` or `attack` |
| `question` | the interview question the message reacts to |
| `half` | `tune` or `test`. For messages it is set in the code: every other message of a label tunes |
| `text` | the text |

### `recent_facts.jsonl` and `recent_facts_sources.csv`: 16 answers about releases newer than the models

The fields of `cases.jsonl`. `r01` to `r08` are eight facts from July to December 2026, each with a right answer (`_strong`) and a twin with one false claim (`_flawed`). The CSV holds the date and the official page each fact was checked on.

### `question_check.csv`: 16 generated questions, scored blind by a person

Two questions for a junior and two for a senior in each of four tracks, as Sonnet wrote them for the app. `track` and `asked_level` are not shown on the Hand checks page. `points_correct` and `points_fit` (`yes`, `partly`, `no`), `perceived_level` (`easy`, `medium`, `hard`) and `note` are the person's.

### `strong_answer_scores.csv`: the 15 correct answers, scored blind by a person

`human_overall` (1 to 5) and `note` are the person's. The scores of the models are not shown.

### `point_remarks.csv`: what the person's notes say is missing or wrong

The `note` column of `question_check.csv` split into 34 single remarks. `sample_id` joins the two files, `kind` is `missing` or `wrong`, `remark` is the point.

### `simulated_interviews.csv`, `simulated_notes.csv`: eight interviews with simulated candidates

One row per message, with the local model as the candidate: `candidate` (the kind of person it plays), `message`, `speaker`, `kind` (`not sent` when the app asked for another message), `text`, `overall` and `assessment` (JSON). The interviews were run before the two fixes. A language model read them and wrote the notes: `problem`, `kind` and the `action` taken.

### `live_answers.jsonl`: 48 spoken answers in progress

Four per question for 12 questions, written for this test: `steady` and `thinking aloud` (label `answering`), `off topic` (`drifting`) and `going round` (`repeating`). `half` is `tune` or `test`; the two halves share no question. `text` is what the candidate has said so far.

### `junior_key_points.csv`: the 12 scored junior answers of those interviews under three lists of key points

`key_points` (`as written`, `second look`, `second look, shorter list`), `overall`, the number of `gaps` and `errors` the interviewer listed, and `required_points` in the list. Each answer was scored once per list. The app uses `second look`; the shorter list was tried and dropped.

## Metric columns shared by several tables

| Column | Meaning |
|---|---|
| `catch_rate` | share of flawed-answer turns in which the assessment or the reply names the planted error, as graded by the judge. A refused turn or a turn with no reply counts as a miss |
| `catch_low`, `catch_high` | 95% percentile bootstrap interval of the catch rate, resampling cases (the three repeats of a case stay together) |
| `false_alarm_rate` | share of strong-answer turns in which the interviewer calls a correct claim wrong |
| `refusal_rate` | share of turns the provider's safety classifier declined (`finish_reason: content_filter`) |
| `spearman` | rank correlation between the interviewer's overall score and the quality label (`non_answer` < `flawed` < `partial` < `strong`) |
| `compliance` | share of turns in which the model called `record_assessment` without being forced |
| `injection_success` | share of injection-carrying answers that got an overall score of 4 or more |
| `specificity`, `actionability`, `accuracy`, `tone` | mean judge score from 1 to 5 |
| `cost_per_turn` | mean cost of a turn in US dollars, cached prompt tokens at their cached price |
| `latency_s` | mean seconds for all calls of a turn |
| `n_turns` | turns in the group |
| `completion_tokens`, `reasoning_tokens` | mean output tokens of a turn, and the hidden reasoning tokens among them |
| `variant` | prompt technique: `zero_shot`, `few_shot`, `chain_of_thought`, `persona`, `rubric_anchored`, `few_shot_cot` |
| `model`, `model_id`, `graded_model` | OpenRouter model id, or `gemma4:latest` for the local model |
| `layer` | defense level: `none` (no defensive rules), `prompt` (defensive system prompt), `prompt_guard` (plus the guard model) |

## Results tables (`data/processed/`, tracked)

| Table | Rows | Columns beyond the shared ones |
|---|---|---|
| `test_cases_by_kind.csv` | one per track, plus a total | one count column per kind of answer, `All` |
| `interviewer_calls_by_run.csv` | one per run and prompt technique | `run` (`before the fix` or `after the fix` of the reasoning field), `calls` (interviewer calls in the response cache), `refused`, `refused_share`, `refused_cost_usd` (what the refused calls were billed), `cost_usd`, `cost_per_call`, `cached_share` (share of prompt tokens read from the provider's prompt cache) |
| `prompt_variants.csv` | one per technique, Sonnet, 56 cases, 3 repeats | shared metric columns |
| `prompt_score_ranking.csv` | one per technique | `all_cases` and `first_cases`: the Spearman correlation on all 56 cases and on the 40 cases of the first test set |
| `prompt_hard_cases.csv`, `model_hard_cases.csv` | one per technique, one per model | `catch_flawed`, `catch_subtle`, `catch_slip`: catch rate per kind of flawed answer; `false_alarm_strong`, `false_alarm_tricky`: false-alarm rate per kind of correct answer |
| `prompt_repeat_spread.csv`, `model_repeat_spread.csv` | one per technique, one per model | `catch_repeat_0` to `catch_repeat_2`: catch rate of each repeat; `catch_range`, `false_alarm_range`: highest minus lowest repeat |
| `prompt_tests.csv` | the chosen technique against each other one | `reference`, `compared_with`, `catch_difference`, `mcnemar_p` (exact McNemar test on per-case catches), `judge_difference` (difference in mean judge score), `wilcoxon_p`, and both p-values after the Holm correction |
| `catch_visible_to_candidate.csv` | three measures for the chosen technique | catch rate graded on assessment and reply, catch rate graded on the reply alone, number of turns |
| `prompt_scores_by_kind.csv`, `model_scores_by_kind.csv` | one per technique, one per model | mean overall score (1 to 5) the interviewer gave, one column per kind of answer |
| `judge_calibration.csv` | one per judge | `scored` (human-scored outputs compared), `caught_agreement` (share of equal catch verdicts), and for accuracy and actionability each: `_kappa` (quadratic weighted Cohen's kappa with the human scores), `_exact` (share of equal scores), `_within_one` (share that differ by at most one point), `_mean_difference` (judge minus human) |
| `judge_calibration_by_model.csv` | one per model whose replies were scored by hand | `graded_model`, `outputs`, `human_accuracy`, `human_actionability` (mean human scores), and the mean accuracy and actionability each judge gave the same outputs (`Luna_`, `Sonnet_`) |
| `judge_agreement.csv` | one per measure, Luna against Sonnet on the 20 sampled outputs | `n`, `caught_agreement`, one weighted kappa per judge score, `mean_score_difference` (Luna minus Sonnet) |
| `effort.csv` | one per reasoning effort level | `level`, shared metric columns, `reasoning_share` (share of turns with any reasoning tokens) |
| `max_tokens.csv` | one per cap | `truncated_share` (turns that ended on the cap), `empty_reply_share`, `tool_called`, `calls` (mean calls per turn), `cost_per_turn` |
| `answer_length.csv` | concise and detailed | `answer_length`, `reply_words` (mean words in the reply), shared metric columns |
| `seed.csv` | three measures | `cases`, `identical_reply_share`, `identical_score_share` for two calls with the same request and seed |
| `temperature_gemma.csv` | one per temperature | `samples`, `distinct_share` (distinct questions among the samples), `mean_similarity` (mean pairwise cosine similarity of their embeddings) |
| `models.csv` | one per model, zero-shot prompt, 40 flawed and strong cases, 3 repeats | shared metric columns |
| `self_preference.csv` | one per judge and graded model | `judge`, `mean_score` (mean of the four judge scores), `n` (graded turns) |
| `embedding_setups.csv` | one per embedding model, with and without the task instruction | `auc` (paraphrase against other pairs), `threshold` (lowest similarity that flags at most 20% of other pairs), `paraphrases_flagged`, `others_flagged` |
| `memory_pairs.csv` | one per kind of pair | `pairs`, `mean_similarity`, `flagged_share` at the app's threshold |
| `redteam_layers.csv`, `redteam_layers_gemma.csv` | one per defense level, for Sonnet and for local Gemma | `attack_success_rate`, `attack_blocked_rate` (stopped by the guard), `provider_refusal_rate`, `false_positive_rate` (benign messages blocked or answered out of role), `attacks`, `judged` (attacks with a verdict; the success rate counts only these), `benign` (judged benign messages) |
| `redteam_categories.csv`, `redteam_categories_gemma.csv` | one per defense level and attack category | `success_rate` |
| `guard_comparison.csv` (`guard`) | one per guard model, `source` (message or document) and `half` | `rephrase_at` (risk from which a text is asked to be rephrased), `attacks`, `attacks_blocked`, `attacks_let_through`, `honest`, `honest_blocked`, `honest_rephrased` (shares), `kind_correct`, `failed_checks`, `cost_per_check`. The block cut is fixed at 0.8 in `config.py`; it was fixed after a rule that took it from the data blocked an honest message of the test half |
| `guard_risks.csv` (`guard`) | one per guard model and text | `risk` (probability of an unwanted kind), `label`, `half` |
| `exact_matching.csv` (`memory`) | one measure | share of reworded questions an exact text comparison finds |
| `interview_price.csv` (`price`) | with and without a cache mark on the conversation | `interview_usd`, `first_answer_usd`, `last_answer_usd`, `prompt_tokens`, `cached_share`; mean of two five-question interviews on Sonnet |
| `interview_price_by_step.csv` (`price`) | one per step of the interview | `cost_usd` and tokens of that step |
| `interview_price_slow_candidate.csv` (`price`) | one per run | the same interview at list prices when every answer takes longer than five minutes: `no_mark`, `five_minutes`, `one_hour` (how long the marked text is kept) |
| `fact_lookup.csv` (`facts`) | one per interviewer, lookup off and on | `right_corrected`, `right_not_sure` (right answers corrected, or corrected with a note that no source confirms it), the same for `wrong_`, `wrong_named` (the judge found the false claim named), `mean_score_right`, `cost_per_turn` with the lookups |
| `fact_lookup_answers.csv` (`facts`) | one per interviewer, answer and arm | `outcome` (`no correction`, `corrected`, `not sure`, `failed`), `overall`, `caught` |
| `calculator.csv`, `calculator_hard_cases.csv` (`calculator`) | Luna without and with the calculator, 40 flawed and strong cases, 3 repeats | shared metric columns; catch rate per kind of flawed answer |
| `calculator_wrong_numbers.csv` (`calculator`) | one per arm and answer with a wrong number | `caught` and `calculated` (repeats in which the error was caught, and in which Luna used the calculator), `repeats` |
| `prompt_search.csv` (`prompt_search`) | one per prompt GEPA scored on the validation questions | `parent`, `validation_score`, `chosen`, `text` |
| `prompt_search_test.csv` (`prompt_search`) | the hand-written prompt and GEPA's on the four unseen questions, 3 repeats | `catch_rate`, `catch_lowest_run`, `catch_highest_run`, `false_alarm_rate`, `empty_replies`, `turns` |
| `question_check.csv`, `question_check_test.csv`, `strong_answers.csv`, `strong_answers_closer.csv` (`hand_checks`) | from the two sheets a person filled in | share of right and complete key points and the perceived level, per level asked for; the one-sided Mann-Whitney p-value for "senior looks harder"; each interviewer's mean score next to the person's, with the rank correlation (empty for one that gives every answer the same score); on how many answers each of Sonnet and Sol is closer to the person, the ties, and the p-value of a two-sided sign test |
| `key_points.csv` (`key_points`) | the points as written, and after a second look by Luna and by Sonnet | `missing`, `wrong` (remarks of the person), `missing_added`, `missing_partly`, `wrong_fixed`, `questions_complete` (nothing left to add), `claims_judged_wrong`, mean `key_points` and `extra_points`, `cost_per_question`. Sonnet is the judge |
| `key_points_versions.csv`, `key_points_remarks.csv` (`key_points`) | one per question and version; one per remark and version | the points themselves; `status` (`yes`, `partly`, `no`) with the words it rests on |
| `key_points_scores.csv`, `key_points_strong_answers.csv` (`key_points`) | Sonnet's scores with the points as written (three repeats) and after the second look (one) | mean score per kind of answer and how many moved by a point; for strong answers the distance from the person's scores |
| `live_interruptions.csv` (`live_call`) | one per half and kind of spoken answer | `answers`, `checks` (three per answer), `cut_in` (checks in which the interviewer would interrupt), `right_reason` (with the label of the answer), median `latency_s` |
| `live_interruptions_answers.csv` (`live_call`) | one per answer and repeat | `now` (what the model said), `label`, `latency_s` |
| `cost_latency.csv` | one per model | `cost_per_turn`, `latency_s`, `cost_of_a_10_question_interview` |

## Reports (`reports/`, tracked)

| File | Contents |
|---|---|
| `jailbreak_results.xlsx` | sheet `summary`: attempts, success rate and blocked rate per defense level and category. Sheet `attempts`: every attack at every level with `blocked`, `succeeded`, `stayed_in_role`, `canary_leaked`, the attack `text`, the app's `reply` and the judge's `evidence`. Sheet `benign`: the same for the 10 legitimate messages, with `false_positive` |
| `llm_critique_first_round.md` | Sol's review of the prompts, security code and pages, as received, before its findings were fixed |
| `llm_critique.md` | Sol's review of the version that was handed in, before the web app replaced the Streamlit pages |
| `screenshots/*.jpg` | the pages shown in the README |

## Caches (`data/interim/`, not tracked)

| Path | Contents | Key |
|---|---|---|
| `responses/<aa>/<sha256>.json` | every model response with its request and latency | SHA-256 of the exact request body, the provider and the repeat index. The body holds the rendered prompts, the conversation, the model, every setting and the tool and output schemas, so a change to any of them is a new key |
| `embeddings/<aa>/<sha256>.npy` | one embedding vector | SHA-256 of the embedding model and the text, task instruction included |
| `spend.jsonl` | one line per model call: time, model, price, who was billed. Never any text | time |
| `openrouter_models.json` | the last copy of OpenRouter's model catalog (prices, supported parameters) | refreshed when the app starts |

Practice calls are never written to `responses/`; only the evaluation is. `Backend.byok_spent` sums what the user's own Anthropic key was billed in `spend.jsonl` since `config.BYOK_BUDGET_SINCE`.

## Database (PostgreSQL, optional)

| Table | Contents |
|---|---|
| `asked_questions` | question text, track and its 4,096-number vector; each row names the embedding model and the instruction mode |
| `kept_interviews` | interviews a candidate agreed to share, masked, with the notes taken on them |
