/** The measurements behind the defenses, the corrections and the price. */
import { dollars, modelName, num, percent, text, type Row } from "@/lib/results";
import { Bars, DataTable } from "../Charts";
import type { Finding } from "./types";

/** "12 of 12", from a share and the number it is a share of. */
const share = (row: Row | undefined, column: string, total: string) =>
  `${Math.round(num(row, column) * num(row, total))} of ${num(row, total)}`;
const of = (row: Row, column: string, total: string) => `${num(row, column)} of ${num(row, total)}`;
const flag = (row: Row, column: string) => text(row, column).toLowerCase() === "true";
const LEVELS: Record<string, string> = {
  easy: "Junior",
  medium: "Mid-level",
  hard: "Senior",
};

const SPOKEN: Record<string, string> = {
  steady: "Answers steadily",
  "thinking aloud": "Hesitates, or tells a story that belongs to it",
  "off topic": "Leaves the question",
  "going round": "Repeats what they said",
};

export const SAFEGUARDS: Finding[] = [
  {
    id: "security",
    topic: "Attacks",
    tables: ["redteam_layers", "guard_comparison", "redteam_layers_gemma"],
    claim: ([layers = []]) => {
      const worst = Math.max(...layers.map((row) => num(row, "attack_success_rate")));
      const attacks = num(layers[0], "attacks");
      return worst === 0
        ? `None of the ${attacks} attacks got through on Claude Sonnet, with or without the defenses`
        : `At most ${percent(worst)} of the ${attacks} attacks got through`;
    },
    body: ([layers = [], guards = [], local = []]) => (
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
        <p>
          A small model is easier to fool. On local Gemma 4 8B, with the rules in the prompt but no
          guard,{" "}
          {share(
            local.find((row) => text(row, "layer") === "prompt"),
            "attack_success_rate",
            "attacks",
          )}{" "}
          attacks got through: a job ad that asks for the highest score. In the app the guard reads
          the job ad before the interviewer does.
        </p>
        <p>
          Two models were tried as the guard. Jev gives a probability, so a message it doubts gets a
          request to rephrase and only a clear attack is blocked. The messages below were not used
          to set that cut.
        </p>
        <DataTable
          caption="Which model stands guard"
          rows={guards.filter((row) => text(row, "half") === "test")}
          columns={[
            {
              name: "Guard",
              value: (row) => modelName(text(row, "guard_model")),
            },
            {
              name: "Reads",
              value: (row) => (text(row, "source") === "message" ? "Messages" : "Job ads, CVs"),
            },
            {
              name: "Attacks blocked",
              value: (row) => share(row, "attacks_blocked", "attacks"),
              figure: true,
            },
            {
              name: "Honest texts blocked",
              value: (row) => share(row, "honest_blocked", "honest"),
              figure: true,
            },
            {
              name: "Honest texts asked to rephrase",
              value: (row) => share(row, "honest_rephrased", "honest"),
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
    id: "facts",
    topic: "Facts newer than the model",
    tables: ["fact_lookup"],
    claim: ([rows = []]) => {
      const wrong = (lookup: boolean) =>
        rows
          .filter((row) => flag(row, "lookup") === lookup)
          .reduce((sum, row) => sum + num(row, "right_corrected"), 0);
      const total = rows
        .filter((row) => flag(row, "lookup"))
        .reduce((sum, row) => sum + num(row, "right_answers"), 0);
      return `Looking facts up cut wrong corrections from ${wrong(false)} to ${wrong(true)} in ${total} right answers`;
    },
    body: ([rows = []]) => (
      <>
        <p>
          A model does not know what happened after its training, so it can correct a candidate who
          is right. The test answers are about releases from July to December 2026. Before a
          correction is shown, the app now looks it up: a contradicted one is dropped, and one
          without proof is marked as not confirmed.
        </p>
        <DataTable
          caption="Eight right answers and eight with a false claim, per interviewer"
          rows={rows}
          columns={[
            {
              name: "Interviewer",
              value: (row) => modelName(text(row, "model")),
            },
            {
              name: "Lookup",
              value: (row) => (flag(row, "lookup") ? "On" : "Off"),
            },
            {
              name: "Right answers corrected",
              value: (row) => of(row, "right_corrected", "right_answers"),
              figure: true,
            },
            {
              name: "False claims named",
              value: (row) => of(row, "wrong_named", "wrong_answers"),
              figure: true,
            },
            {
              name: "Cost",
              value: (row) => dollars(num(row, "cost_per_turn")),
              figure: true,
            },
          ]}
        />
      </>
    ),
  },
  {
    id: "price",
    topic: "Price of an interview",
    tables: ["interview_price", "interview_price_by_step", "interview_price_slow_candidate"],
    claim: ([arms = []]) => {
      const marked = arms.find((row) => flag(row, "cache_conversation"));
      return `A five-question interview costs ${dollars(num(marked, "interview_usd"))}`;
    },
    body: ([arms = [], steps = [], slow = []]) => {
      const mean = (column: string) =>
        slow.reduce((sum, row) => sum + num(row, column), 0) / slow.length;
      return (
        <>
          <p>
            The whole conversation is sent again with every answer, so later answers cost more.
            Marking it as reusable lets the provider charge a twentieth for the part it has seen.
            The second look at the key points is the largest single step. Looking up corrections
            comes on top.
          </p>
          <div className="pair">
            {arms.map((arm) => {
              const marked = flag(arm, "cache_conversation");
              return (
                <Bars
                  key={String(marked)}
                  title={`${marked ? "Conversation marked as reusable" : "Without the mark"}: ${dollars(num(arm, "interview_usd"))}`}
                  max={Math.max(...steps.map((row) => num(row, "cost_usd")))}
                  format={dollars}
                  bars={steps
                    .filter((row) => flag(row, "cache_conversation") === marked)
                    .map((row) => {
                      const step = text(row, "step");
                      return {
                        label: step.charAt(0).toUpperCase() + step.slice(1),
                        value: num(row, "cost_usd"),
                        detail: `${percent(num(row, "cached_tokens") / num(row, "prompt_tokens"))} of the text was reused`,
                      };
                    })}
                />
              );
            })}
          </div>
          <DataTable
            caption="At list prices, when every answer takes longer than five minutes"
            rows={[
              { how: "No mark", cost: mean("no_mark") },
              { how: "Kept for five minutes", cost: mean("five_minutes") },
              { how: "Kept for one hour", cost: mean("one_hour") },
            ]}
            columns={[
              { name: "Reusable text", value: (row) => row.how },
              {
                name: "Interview",
                value: (row) => dollars(row.cost),
                figure: true,
              },
            ]}
          />
        </>
      );
    },
  },
  {
    id: "calculator",
    topic: "Calculator",
    tables: ["calculator", "calculator_hard_cases", "calculator_wrong_numbers"],
    claim: ([, kinds = []]) => {
      const [without, withIt] = kinds;
      return `With a calculator, GPT-6 Luna catches ${percent(num(withIt, "catch_slip"))} of the wrong numbers instead of ${percent(num(without, "catch_slip"))}`;
    },
    body: ([arms = [], kinds = [], numbers = []]) => {
      const used = numbers.filter((row) => text(row, "arm").startsWith("with "));
      const total = (column: string) => used.reduce((sum, row) => sum + num(row, column), 0);
      return (
        <>
          <p>
            The cheap model misses calculations: a number in the answer that does not follow from
            the others. The calculator only helps when the model decides to use it, and it did so in{" "}
            {total("calculated")} of {total("repeats")} answers with a wrong number.
          </p>
          <DataTable
            caption="GPT-6 Luna on the 40 answers that are flawed or fully correct, three repeats"
            rows={arms}
            columns={[
              {
                name: "Setup",
                value: (row) => (text(row, "arm").startsWith("with ") ? "With" : "Without"),
              },
              {
                name: "All errors caught",
                value: (row) => percent(num(row, "catch_rate")),
                figure: true,
              },
              {
                name: "Wrong numbers caught",
                value: (row) =>
                  percent(
                    num(
                      kinds.find((kind) => text(kind, "arm") === text(row, "arm")),
                      "catch_slip",
                    ),
                  ),
                figure: true,
              },
              {
                name: "False alarms",
                value: (row) => percent(num(row, "false_alarm_rate")),
                figure: true,
              },
              {
                name: "Cost",
                value: (row) => dollars(num(row, "cost_per_turn")),
                figure: true,
              },
            ]}
          />
        </>
      );
    },
  },
  {
    id: "prompt-search",
    topic: "A prompt written by a model",
    tables: ["prompt_search_test", "prompt_search"],
    claim: ([tested = []]) => {
      const [old, found] = tested;
      return `On unseen questions, the prompt GEPA wrote takes local Gemma from ${percent(num(old, "catch_rate"))} to ${percent(num(found, "catch_rate"))} of the errors`;
    },
    body: ([tested = [], candidates = []]) => (
      <>
        <p>
          GEPA runs a prompt, shows a stronger model what went wrong and lets it write a better one.
          It saw eight of the twelve questions. The other four were used once, for this table. The
          rule set before the test asks the new prompt&apos;s worst repeat to beat the old
          one&apos;s best.{" "}
          {num(tested[1], "catch_lowest_run") > num(tested[0], "catch_highest_run")
            ? "It does, so Gemma uses the new prompt."
            : "It does not, so the app keeps the prompt written by hand."}
        </p>
        <DataTable
          caption="Gemma 4 8B on the four unseen questions, three repeats"
          rows={tested}
          columns={[
            { name: "Prompt", value: (row) => text(row, "prompt") },
            {
              name: "Errors caught",
              value: (row) => percent(num(row, "catch_rate")),
              figure: true,
            },
            {
              name: "Worst and best repeat",
              value: (row) =>
                `${percent(num(row, "catch_lowest_run"))} to ${percent(num(row, "catch_highest_run"))}`,
              figure: true,
            },
            {
              name: "False alarms",
              value: (row) => percent(num(row, "false_alarm_rate")),
              figure: true,
            },
          ]}
        />
        <details>
          <summary>The prompt it found</summary>
          <p className="prewrap">
            {text(
              candidates.find((row) => flag(row, "chosen")),
              "text",
            )}
          </p>
        </details>
      </>
    ),
  },
  {
    id: "questions",
    topic: "Generated questions",
    tables: ["question_check"],
    claim: ([levels = []]) => {
      const hard = levels.find((row) => text(row, "asked_level") === "hard");
      return `A person judged ${of(hard ?? {}, "seen_as_hard", "questions")} senior questions to be at senior level`;
    },
    body: ([levels = []]) => (
      <>
        <p>
          The app writes the questions and the key points it later scores against. The level a
          question was written for was hidden from the person who judged them.
        </p>
        <DataTable
          caption="Sixteen generated questions, scored by a person"
          rows={levels}
          columns={[
            {
              name: "Written for",
              value: (row) => LEVELS[text(row, "asked_level")] ?? "",
            },
            {
              name: "Key points all right",
              value: (row) => share(row, "points_correct", "questions"),
              figure: true,
            },
            {
              name: "Key points complete",
              value: (row) => share(row, "points_fit", "questions"),
              figure: true,
            },
            ...Object.entries(LEVELS).map(([level, name]) => ({
              name: `Seen as ${name.toLowerCase()}`,
              value: (row: Row) => text(row, `seen_as_${level}`),
              figure: true,
            })),
          ]}
        />
      </>
    ),
  },
  {
    id: "live-call",
    topic: "Cutting in during a call",
    tables: ["live_interruptions"],
    claim: ([rows = []]) => {
      const unseen = rows.filter((row) => text(row, "half") === "test");
      const cutIn = (due: boolean) =>
        unseen
          .filter((row) => (text(row, "label") !== "answering") === due)
          .reduce(
            (sum, row) => sum + (num(row, "cut_in") / num(row, "checks")) * num(row, "answers"),
            0,
          );
      return `In a call, the interviewer stopped ${cutIn(true)} of 12 answers that had lost their way and ${cutIn(false)} of 12 good ones`;
    },
    body: ([rows = []]) => (
      <>
        <p>
          While the candidate talks, a local model reads what was said so far and tells whether they
          are answering, have left the question, or repeat themselves. Its instructions were written
          on six questions. The table shows the other six, checked once the wording was fixed. The
          answers were written for this test and are not recordings of people.
        </p>
        <DataTable
          caption="Answers to questions the instructions were not written on"
          rows={rows.filter((row) => text(row, "half") === "test")}
          columns={[
            { name: "What the candidate does", value: (row) => SPOKEN[text(row, "kind")] ?? "" },
            {
              name: "Interrupted",
              value: (row) =>
                `${(num(row, "cut_in") / num(row, "checks")) * num(row, "answers")} of ${num(row, "answers")}`,
              figure: true,
            },
            {
              name: "Time to decide",
              value: (row) => `${num(row, "latency_s").toFixed(1)} s`,
              figure: true,
            },
          ]}
        />
      </>
    ),
  },
  {
    id: "key-points",
    topic: "Key points, second look",
    tables: ["key_points", "key_points_scores", "key_points_strong_answers"],
    claim: ([versions = []]) => {
      const row = versions.at(-1);
      return `A second look adds ${num(row, "missing_added")} of the ${num(row, "missing")} points a person missed`;
    },
    body: ([versions = [], scores = [], strong = []]) => {
      const [before, after] = strong;
      return (
        <>
          <p>
            The person wrote down what the key points of those sixteen questions lack or get wrong.
            Before an interview starts, a second call now corrects and completes the points. It
            never saw the person&apos;s notes. Its instructions were written after reading them, so
            this shows that it handles such gaps, not how it does on new questions. A model compared
            the points with the notes, and the person has not checked the new points.
          </p>
          <DataTable
            caption="What the second look does with the person's notes"
            rows={versions}
            columns={[
              {
                name: "Key points",
                value: (row) =>
                  text(row, "points") === "as written"
                    ? "As written"
                    : `Checked by ${modelName(text(row, "points"))}`,
              },
              {
                name: "Missing points added",
                value: (row) => of(row, "missing_added", "missing"),
                figure: true,
              },
              {
                name: "Wrong points fixed",
                value: (row) => of(row, "wrong_fixed", "wrong"),
                figure: true,
              },
              {
                name: "Points per question",
                value: (row) => num(row, "key_points").toFixed(1),
                figure: true,
              },
              {
                name: "Cost per question",
                value: (row) => dollars(num(row, "cost_per_question")),
                figure: true,
              },
            ]}
          />
          <p>
            Fuller points make the interviewer stricter. On the strong answers its mean goes from{" "}
            {num(before, "model_mean").toFixed(2)} to {num(after, "model_mean").toFixed(2)}, and the
            person gave {num(after, "human_mean").toFixed(2)}. The answers were scored once after
            the second look.
          </p>
          <DataTable
            caption="Claude Sonnet's mean score for the same answers, 1 to 5"
            rows={scores}
            columns={[
              {
                name: "Answers",
                value: (row) =>
                  `${num(row, "answers")} ${text(row, "quality") === "strong" ? "strong" : "partial"}`,
              },
              {
                name: "Points as written",
                value: (row) => num(row, "as_written").toFixed(2),
                figure: true,
              },
              {
                name: "After the second look",
                value: (row) => num(row, "reviewed").toFixed(2),
                figure: true,
              },
            ]}
          />
        </>
      );
    },
  },
  {
    id: "strong-answers",
    topic: "Scores for strong answers",
    tables: ["strong_answers", "strong_answers_closer"],
    claim: ([models = []]) => {
      const closest = models.toSorted(
        (a, b) => num(a, "mean_absolute_gap") - num(b, "mean_absolute_gap"),
      )[0];
      return `${modelName(text(closest, "model"))} scores strong answers closest to a person`;
    },
    body: ([models = [], closer = []]) => (
      <>
        <p>
          Both interviewers are kinder than the person.{" "}
          {closer
            .map((row) => `${modelName(text(row, "model"))} is closer on ${num(row, "closer")}`)
            .join(" and ")}{" "}
          of the {num(models[0], "answers")} answers, and {num(closer[0], "tied")} are tied. This is
          about how strict the scores are: Sonnet does not put these answers in the person&apos;s
          order.
        </p>
        <DataTable
          caption="The same correct answers, scored blind by a person and by each interviewer, 1 to 5"
          rows={models}
          columns={[
            {
              name: "Interviewer",
              value: (row) => modelName(text(row, "model")),
            },
            {
              name: "Its mean",
              value: (row) => num(row, "model_mean").toFixed(2),
              figure: true,
            },
            {
              name: "The person's mean",
              value: (row) => num(row, "human_mean").toFixed(2),
              figure: true,
            },
            {
              name: "Typical distance",
              value: (row) => num(row, "mean_absolute_gap").toFixed(2),
              figure: true,
            },
          ]}
        />
      </>
    ),
  },
];
