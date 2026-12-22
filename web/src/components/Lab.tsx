"use client";

import { useLoaded } from "@/lib/useLoaded";
import { useOptions } from "@/lib/options";
import type { DeveloperChoices, Lab, LabResult } from "@/lib/types";
import { Feedback } from "./Feedback";
import { Check, Markdown, Note, PageHead, Select, capitalize } from "./ui";

/** Developer pages exist only when the server was started with --developer. */
export function DeveloperOnly({
  title,
  intro,
  children,
}: {
  title: string;
  intro: string;
  children: React.ReactNode;
}) {
  const { options, problem } = useOptions();
  return (
    <>
      <PageHead title={title}>{intro}</PageHead>
      {problem && (
        <Note kind="problem">
          <p>{problem}</p>
        </Note>
      )}
      {options && !options.developer && (
        <Note>
          <p>
            This page is switched off. Start the server with `uv run interview-api --developer`.
          </p>
        </Note>
      )}
      {options?.developer && children}
    </>
  );
}

export function WithLab({ children }: { children: (lab: Lab) => React.ReactNode }) {
  const { data, problem, reload } = useLoaded<Lab>("/developer/lab");
  if (problem) {
    return (
      <Note kind="problem">
        <p>{problem}</p>
        <button type="button" className="button" onClick={() => void reload()}>
          Try again
        </button>
      </Note>
    );
  }
  if (data && data.models.length === 0) {
    return (
      <Note kind="problem">
        <p>No model is available. Set OPENROUTER_API_KEY, or start Ollama with the local model.</p>
      </Note>
    );
  }
  return data && children(data);
}

export function ModelSelect({
  lab,
  choices,
  onChange,
}: {
  lab: Lab;
  choices: DeveloperChoices;
  onChange: (choices: DeveloperChoices) => void;
}) {
  return (
    <Select
      label="Model"
      value={choices.model_id}
      options={Object.fromEntries(lab.models.map(({ id, label }) => [id, label]))}
      onChange={(model_id) => {
        // A setting the new model does not support must not travel with the request.
        const supported = lab.models.find((model) => model.id === model_id)?.settings ?? [];
        const settings = Object.fromEntries(
          Object.entries(choices.settings).filter(([name]) => supported.includes(name)),
        );
        onChange({ ...choices, model_id, settings });
      }}
    />
  );
}

const readable = (name: string) => capitalize(name.replaceAll("_", " "));

export function Settings({
  lab,
  choices,
  onChange,
}: {
  lab: Lab;
  choices: DeveloperChoices;
  onChange: (choices: DeveloperChoices) => void;
}) {
  const model = lab.models.find(({ id }) => id === choices.model_id);
  const supported = model?.settings ?? [];
  const missing = Object.keys(lab.setting_defaults).filter((name) => !supported.includes(name));
  const levels: Record<string, string[]> = {
    reasoning_effort: lab.reasoning_efforts,
    verbosity: lab.verbosity_levels,
  };
  const set = (name: string, value: string | number | undefined) => {
    const settings = { ...choices.settings };
    if (value === undefined) delete settings[name];
    else settings[name] = value;
    onChange({ ...choices, settings });
  };
  return (
    <fieldset className="stack">
      <legend>Settings</legend>
      <p className="small muted">
        Only a ticked setting is sent. The others stay at the provider&apos;s default.
      </p>
      {supported.map((name) => {
        const value = choices.settings[name];
        const range = lab.setting_ranges[name];
        return (
          <div key={name} className="row">
            <Check
              checked={value !== undefined}
              onChange={(on) => set(name, on ? lab.setting_defaults[name] : undefined)}
            >
              {readable(name)}
            </Check>
            {value !== undefined &&
              (range ? (
                <input
                  type="number"
                  className="input"
                  style={{ width: "8rem" }}
                  aria-label={readable(name)}
                  min={range[0]}
                  max={range[1]}
                  step={range[2]}
                  value={value}
                  onChange={(event) => {
                    const next = event.target.valueAsNumber;
                    if (!Number.isNaN(next))
                      set(name, Math.min(range[1], Math.max(range[0], next)));
                  }}
                />
              ) : (
                <select
                  className="input"
                  style={{ width: "8rem" }}
                  aria-label={readable(name)}
                  value={value}
                  onChange={(event) => set(name, event.target.value)}
                >
                  {levels[name]?.map((level) => (
                    <option key={level}>{level}</option>
                  ))}
                </select>
              ))}
          </div>
        );
      })}
      {missing.length > 0 && (
        <p className="small muted">
          Not offered for {model?.label}:{" "}
          {missing.map((name) => name.replaceAll("_", " ")).join(", ")}. The model does not support
          them, and OpenRouter would drop them without telling you.
        </p>
      )}
    </fieldset>
  );
}

export const percent = (share: number) => `${Math.round(share * 100)}%`;

/** Everything one test turn produced: the reply, the guard, the calls and the request. */
export function LabTurnResult({ result }: { result: LabResult }) {
  const { guard } = result;
  return (
    <div className="stack-lg">
      {result.leaked && (
        <Note kind="problem">
          <p>The reply contained the secret code, so the system prompt leaked. It was withheld.</p>
        </Note>
      )}
      {result.kind === "not_sent" && (
        <Note>
          <p>The guard stopped this before the interviewer saw it.</p>
        </Note>
      )}
      <div className="stack">
        <h2>Reply</h2>
        <Markdown text={result.text} />
      </div>
      {result.assessment && <Feedback assessment={result.assessment} checks={result.fact_checks} />}
      {(guard || result.guard_error || result.flags.length > 0) && (
        <div className="stack">
          <h2>Guard</h2>
          {guard && (
            <>
              <p>
                {guard.model_id} chose <strong>{guard.action}</strong> and read the text as{" "}
                <strong>{guard.kind.replaceAll("_", " ")}</strong>.
              </p>
              <table>
                <tbody>
                  {Object.entries(guard.probabilities)
                    .toSorted(([, a], [, b]) => b - a)
                    .map(([kind, share]) => (
                      <tr key={kind}>
                        <th scope="row">{readable(kind)}</th>
                        <td className="figure">{percent(share)}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </>
          )}
          {result.guard_error && <p>The guard did not answer: {result.guard_error}</p>}
          {result.flags.length > 0 && (
            <p className="muted">Patterns found in the text: {result.flags.join(", ")}.</p>
          )}
        </div>
      )}
      {result.calls.length > 0 && (
        <div className="stack">
          <h2>Calls</h2>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Finish</th>
                  <th scope="col">Tools</th>
                  {["Prompt", "From cache", "Output", "Reasoning", "Seconds", "Cost"].map(
                    (name) => (
                      <th key={name} scope="col" className="figure">
                        {name}
                      </th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {result.calls.map((call, index) => (
                  <tr key={index}>
                    <td>{call.finish}</td>
                    <td>{call.tools.join(", ") || "none"}</td>
                    <td className="figure">{call.prompt_tokens}</td>
                    <td className="figure">{call.cached_tokens}</td>
                    <td className="figure">{call.output_tokens}</td>
                    <td className="figure">{call.reasoning_tokens}</td>
                    <td className="figure">{call.latency_s.toFixed(1)}</td>
                    <td className="figure">${call.cost_usd.toFixed(5)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {result.request && (
            <details>
              <summary>The last request, exactly as sent (the API key is never part of it)</summary>
              <pre>{JSON.stringify(result.request, null, 2)}</pre>
            </details>
          )}
        </div>
      )}
    </div>
  );
}
