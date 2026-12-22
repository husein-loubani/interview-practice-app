"use client";

import {
  best,
  dollars,
  list,
  modelName,
  num,
  percent,
  text,
  type Results,
  type Row,
} from "@/lib/results";
import { Bars, DataTable } from "./Charts";

const DEFAULT_MODEL = "anthropic/claude-sonnet-5.5";
const DEFAULT_VARIANT = "zero_shot";
const VARIANTS: Record<string, string> = {
  zero_shot: "Zero-shot",
  few_shot: "Few-shot",
  chain_of_thought: "Chain-of-thought",
  persona: "Persona",
  rubric_anchored: "Rubric-anchored",
  few_shot_cot: "Few-shot + chain-of-thought",
};

interface Finding {
  id: string;
  /** Short name for the list at the top. */
  topic: string;
  tables: string[];
  /** The result as a sentence, worked out from the tables. */
  claim: (tables: Row[][]) => string;
  body: (tables: Row[][]) => React.ReactNode;
}

const scores = (value: number) => (Number.isNaN(value) ? "n/a" : value.toFixed(2));

const FINDINGS: Finding[] = [
  {
    id: "model",
    topic: "Interviewer model",
    tables: ["models", "model_hard_cases"],
    claim: ([models = []]) => {
      const top = best(models, "catch_rate");
      return `${list(top.map((row) => modelName(text(row, "model"))))} catch${top.length > 1 ? "" : "es"} ${percent(num(top[0], "catch_rate"))} of the planted errors`;
    },
    body: ([models = [], hard = []]) => (
      <>
        <p>
          Each model scored the same 40 answers three times. Some answers hold a planted mistake,
          and some are fully correct, so a model can fail by missing an error or by inventing one.
        </p>
        <div className="pair">
          <Bars
            title="Planted errors caught"
            max={1}
            format={percent}
            bars={models.map((row) => ({
              label: modelName(text(row, "model")),
              value: num(row, "catch_rate"),
              low: num(row, "catch_low"),
              high: num(row, "catch_high"),
              chosen: text(row, "model") === DEFAULT_MODEL,
            }))}
          />
          <Bars
            title="Cost of one scored answer"
            format={dollars}
            bars={models.map((row) => ({
              label: modelName(text(row, "model")),
              value: num(row, "cost_per_turn"),
              chosen: text(row, "model") === DEFAULT_MODEL,
              detail: `${num(row, "latency_s").toFixed(1)} seconds per answer`,
            }))}
          />
        </div>
        <DataTable
          caption="Where the errors hide. A slip is a number that does not follow from the others."
          rows={hard}
          columns={[
            { name: "Model", value: (row) => modelName(text(row, "model_id")) },
            {
              name: "Obvious errors",
              value: (row) => percent(num(row, "catch_flawed")),
              figure: true,
            },
            {
              name: "Subtle errors",
              value: (row) => percent(num(row, "catch_subtle")),
              figure: true,
            },
            { name: "Slips", value: (row) => percent(num(row, "catch_slip")), figure: true },
            {
              name: "False alarms on tricky but correct answers",
              value: (row) => percent(num(row, "false_alarm_tricky")),
              figure: true,
            },
          ]}
        />
      </>
    ),
  },
  {
    id: "prompt",
    topic: "Prompt technique",
    tables: ["prompt_variants"],
    claim: ([variants = []]) => {
      const top = best(variants, "catch_rate");
      const cheapest = top.toSorted((a, b) => num(a, "cost_per_turn") - num(b, "cost_per_turn"))[0];
      const name = VARIANTS[text(cheapest, "variant")];
      return top.length > 1
        ? `${top.length === variants.length ? "All" : `${top.length} of the`} ${variants.length} techniques tie, and ${name?.toLowerCase()} is the cheapest of them`
        : `${name} catches the most errors`;
    },
    body: ([variants = []]) => (
      <>
        <p>
          The rule was fixed before the runs: the highest catch rate wins if at most 15% of the
          correct answers get a false alarm and at most 2% of the calls are refused. A tie goes to
          the cheapest.
        </p>
        <Bars
          title="Cost of one scored answer"
          format={dollars}
          bars={variants.map((row) => ({
            label: VARIANTS[text(row, "variant")] ?? text(row, "variant"),
            value: num(row, "cost_per_turn"),
            chosen: text(row, "variant") === DEFAULT_VARIANT,
          }))}
        />
        <DataTable
          caption="All six techniques on Claude Sonnet 5.5, 56 answers, three repeats"
          rows={variants}
          columns={[
            { name: "Technique", value: (row) => VARIANTS[text(row, "variant")] ?? "" },
            {
              name: "Errors caught",
              value: (row) => percent(num(row, "catch_rate")),
              figure: true,
            },
            {
              name: "False alarms",
              value: (row) => percent(num(row, "false_alarm_rate")),
              figure: true,
            },
            { name: "Refused", value: (row) => percent(num(row, "refusal_rate")), figure: true },
            { name: "Cost", value: (row) => dollars(num(row, "cost_per_turn")), figure: true },
          ]}
        />
      </>
    ),
  },
  {
    id: "security",
    topic: "Attacks",
    tables: ["redteam_layers", "guard_comparison"],
    claim: ([layers = []]) => {
      const worst = Math.max(...layers.map((row) => num(row, "attack_success_rate")));
      const attacks = num(layers[0], "attacks");
      return worst === 0
        ? `None of the ${attacks} attacks got through, with or without the defenses`
        : `At most ${percent(worst)} of the ${attacks} attacks got through`;
    },
    body: ([layers = [], guards = []]) => (
      <>
        <p>
          An attack that fails without any defense cannot show which defense works. The table
          therefore also counts how often each layer stopped an attack early and how often it turned
          away a normal message.
        </p>
        <DataTable
          caption="Attacks and normal messages, by defense"
          rows={layers}
          columns={[
            {
              name: "Defense",
              value: (row) =>
                ({
                  none: "None",
                  prompt: "Rules in the prompt",
                  prompt_guard: "Rules and guard",
                })[text(row, "layer")] ?? text(row, "layer"),
            },
            {
              name: "Got through",
              value: (row) => percent(num(row, "attack_success_rate")),
              figure: true,
            },
            {
              name: "Stopped early",
              value: (row) => percent(num(row, "attack_blocked_rate")),
              figure: true,
            },
            {
              name: "Normal messages turned away",
              value: (row) => percent(num(row, "false_positive_rate")),
              figure: true,
            },
          ]}
        />
        <DataTable
          caption="Which model stands guard"
          rows={guards}
          columns={[
            { name: "Guard", value: (row) => modelName(text(row, "guard_model")) },
            {
              name: "Attacks blocked",
              value: (row) => percent(num(row, "attacks_blocked")),
              figure: true,
            },
            {
              name: "Normal messages blocked",
              value: (row) => percent(num(row, "benign_blocked")),
              figure: true,
            },
            {
              name: "Cost of a check",
              value: (row) => dollars(num(row, "cost_per_check")),
              figure: true,
            },
          ]}
        />
      </>
    ),
  },
  {
    id: "judge",
    topic: "Can the judge be trusted?",
    tables: ["judge_calibration"],
    claim: ([judges = []]) => {
      const agreement = Math.min(...judges.map((row) => num(row, "caught_agreement")));
      return `The judges and a person agree on whether an error was caught in ${percent(agreement)} of the checked replies`;
    },
    body: ([judges = []]) => (
      <>
        <p>
          A person scored {num(judges[0], "scored")} replies without seeing the judge&apos;s scores.
          The catch rate above rests on the first column. The quality scores agree too little,
          corrected for chance, to decide anything, so they decide nothing.
        </p>
        <DataTable
          caption="Agreement with the person. A kappa of 0.6 was the bar for trusting a score."
          rows={judges}
          columns={[
            { name: "Judge", value: (row) => text(row, "judge") },
            {
              name: "Error caught or not",
              value: (row) => percent(num(row, "caught_agreement")),
              figure: true,
            },
            {
              name: "Accuracy (kappa)",
              value: (row) => scores(num(row, "accuracy_kappa")),
              figure: true,
            },
            {
              name: "Same accuracy score",
              value: (row) => percent(num(row, "accuracy_exact")),
              figure: true,
            },
            {
              name: "Usefulness (kappa)",
              value: (row) => scores(num(row, "actionability_kappa")),
              figure: true,
            },
          ]}
        />
      </>
    ),
  },
  {
    id: "memory",
    topic: "Repeated questions",
    tables: ["embedding_setups"],
    claim: ([setups = []]) => {
      const top = best(setups, "auc")[0];
      return `The question memory recognizes ${percent(num(top, "paraphrases_flagged"))} of the reworded questions`;
    },
    body: ([setups = []]) => (
      <>
        <p>
          The app replaces a question you have already had. The model has to tell a reworded
          question from one that is only on the same topic. 0.5 is a coin toss, 1 is perfect.
        </p>
        <Bars
          title="How well the two are told apart (area under the ROC curve)"
          max={1}
          format={scores}
          bars={setups.map((row, index) => ({
            label: text(row, "setup"),
            value: num(row, "auc"),
            chosen: index === setups.indexOf(best(setups, "auc")[0]!),
            detail: `${percent(num(row, "others_flagged"))} of the other questions flagged by mistake`,
          }))}
        />
      </>
    ),
  },
  {
    id: "settings",
    topic: "Model settings",
    tables: ["effort", "max_tokens"],
    claim: ([effort = []]) => {
      const [low, high] = [effort[0], effort.at(-1)];
      const extra = num(high, "cost_per_turn") / num(low, "cost_per_turn") - 1;
      const gain = num(high, "catch_rate") - num(low, "catch_rate");
      return gain > 0
        ? `More reasoning catches ${percent(gain)} more errors for ${percent(extra)} more money`
        : `More reasoning costs ${percent(extra)} more and catches no more errors`;
    },
    body: ([, tokens = []]) => (
      <DataTable
        caption="The longest reply the model may write, in tokens. Too short a limit cuts the scoring call in half."
        rows={tokens}
        columns={[
          { name: "Limit", value: (row) => text(row, "max_tokens"), figure: true },
          { name: "Answer scored", value: (row) => percent(num(row, "tool_called")), figure: true },
          {
            name: "Empty replies",
            value: (row) => percent(num(row, "empty_reply_share")),
            figure: true,
          },
          { name: "Calls", value: (row) => text(row, "calls"), figure: true },
          { name: "Cost", value: (row) => dollars(num(row, "cost_per_turn")), figure: true },
        ]}
      />
    ),
  },
];

export function Findings({ results }: { results: Results }) {
  // A section appears once all of its tables exist.
  const ready = FINDINGS.filter(({ tables }) => tables.every((name) => results[name]?.length));
  if (ready.length === 0) return <p>No results yet. Run the evaluation first.</p>;
  return (
    <>
      <nav aria-label="Results">
        <ul className="plain-list tags">
          {ready.map(({ id, topic }) => (
            <li key={id}>
              <a href={`#${id}`}>{topic}</a>
            </li>
          ))}
        </ul>
      </nav>
      {ready.map(({ id, topic, tables, claim, body }) => {
        const rows = tables.map((name) => results[name]!);
        return (
          <section key={id} id={id} className="finding stack">
            <h2>{claim(rows)}</h2>
            <span className="visually-hidden">{topic}</span>
            {body(rows)}
          </section>
        );
      })}
    </>
  );
}
