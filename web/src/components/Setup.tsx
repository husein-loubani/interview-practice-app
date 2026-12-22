"use client";

import { Phone } from "lucide-react";
import { useOptions, loadOptions } from "@/lib/options";
import { DEVELOPER, TASK, open, prepare, setCall, startOver } from "@/lib/interview";
import { useRef } from "react";
import { useStored } from "@/lib/store";
import { useTask } from "@/lib/tasks";
import type { DeveloperChoices, Interview, Options, Setup } from "@/lib/types";
import { canRecord, canSpeak } from "@/lib/voice";
import { Portrait } from "./Portrait";
import { Check, Choices, Note, Select, TaskStatus, TextField, capitalize } from "./ui";

/** What each interviewer does differently, as their instructions say. */
const MANNERS: Record<string, string> = {
  friendly: "Warm. Starts with what you got right.",
  neutral: "Even-toned. Praises only what the answer earns.",
  strict: "Demanding. Presses on vague claims.",
};
const named = (items: string[]) =>
  Object.fromEntries(items.map((item) => [item, capitalize(item)]));

/** What is missing on the server, and how to fix it. */
export function ServerProblems() {
  const { options, problem } = useOptions();
  if (problem) {
    return (
      <Note kind="problem">
        <p>{problem} The pages need the API server, which starts with `uv run interview-api`.</p>
        <button type="button" className="button" onClick={() => void loadOptions()}>
          Check again
        </button>
      </Note>
    );
  }
  if (options && !options.status.key) {
    return (
      <Note kind="problem">
        <p>
          The server has no OPENROUTER_API_KEY, so it cannot reach the interviewer. Set it and
          restart the server.
        </p>
      </Note>
    );
  }
  if (options && !options.status.models) {
    return (
      <Note kind="problem">
        <p>The server cannot load the list of models. Check its internet connection.</p>
        <button type="button" className="button" onClick={() => void loadOptions()}>
          Check again
        </button>
      </Note>
    );
  }
  return null;
}

export function SetupPage({ interview }: { interview: Interview | null }) {
  const { options } = useOptions();
  if (!options) return <ServerProblems />;
  return <SetupForm options={options} interview={interview} />;
}

function SetupForm({ options, interview }: { options: Options; interview: Interview | null }) {
  const [saved, save] = useStored<Partial<Setup> | null>("setup", null);
  const [used, setUsed] = useStored<Setup | null>("setup-used", null);
  const [developer, setDeveloper] = useStored<DeveloperChoices | null>(DEVELOPER, null);
  const task = useTask(TASK);
  const setup: Setup = { ...options.defaults, job_ad: "", cv: "", share: false, ...saved };
  const set = (change: Partial<Setup>) => save({ ...setup, ...change });
  const busy = task.stage !== undefined;
  const changed = interview !== null && JSON.stringify(setup) !== JSON.stringify(used);
  const panel = useRef<HTMLElement>(null);
  const write = () => {
    setUsed(setup);
    // On a phone the questions appear below the form.
    panel.current?.scrollIntoView({ block: "nearest" });
    void prepare({ ...setup, job_title: setup.job_title.trim() || options.defaults.job_title });
  };
  const start = (call: boolean) => {
    setCall(call);
    void open();
  };
  const [fewest, most] = options.question_count;

  return (
    <div className="split">
      <form
        className="stack-lg"
        onSubmit={(event) => {
          event.preventDefault();
          write();
        }}
      >
        <fieldset>
          <legend>Interviewer</legend>
          <div className="faces">
            {options.personas.map((persona) => (
              <label key={persona} className="face">
                <input
                  type="radio"
                  name="persona"
                  checked={setup.persona === persona}
                  onChange={() => set({ persona })}
                />
                <Portrait persona={persona} size={320} />
                <span className="face-name">{capitalize(persona)}</span>
              </label>
            ))}
          </div>
          <p className="small muted">{MANNERS[setup.persona]}</p>
        </fieldset>
        <div className="stack">
          <TextField
            label="Job title"
            value={setup.job_title}
            onChange={(job_title) => set({ job_title })}
            limit={options.limits.short}
          />
          <Select
            label="Round"
            value={setup.track}
            options={options.tracks}
            onChange={(track) => set({ track })}
          />
          <Select
            label="Level"
            value={setup.difficulty}
            options={options.levels}
            onChange={(difficulty) => set({ difficulty })}
          />
          <Choices
            label="Feedback"
            value={setup.answer_length}
            options={named(options.answer_lengths)}
            onChange={(answer_length) => set({ answer_length })}
          />
          <div className="field">
            <label htmlFor="question-count">
              Questions: <span className="numbers">{setup.num_questions}</span>
            </label>
            <input
              id="question-count"
              type="range"
              min={fewest}
              max={most}
              value={setup.num_questions}
              onChange={(event) => set({ num_questions: Number(event.target.value) })}
            />
          </div>
        </div>
        <details open={Boolean(setup.job_ad || setup.cv) || undefined}>
          <summary>Fit it to a job (optional)</summary>
          <div className="stack">
            <TextField
              label="Job description"
              rows={7}
              value={setup.job_ad}
              onChange={(job_ad) => set({ job_ad })}
              limit={options.limits.job_ad}
            />
            <TextField
              label="Your CV or background"
              rows={6}
              value={setup.cv}
              onChange={(cv) => set({ cv })}
              limit={options.limits.cv}
              hint="Names, emails and phone numbers are replaced before a model reads it."
            />
          </div>
        </details>
        <Check checked={setup.share} onChange={(share) => set({ share })}>
          Keep this interview on this server so its mistakes can be studied.
          <span className="muted"> Without this, nothing you write is saved.</span>
        </Check>
        {developer && (
          <Note>
            <p>
              This interview uses the Prompt lab settings: {developer.model_id}, {developer.variant}
              .
            </p>
            <button type="button" className="button" onClick={() => setDeveloper(null)}>
              Use the normal settings
            </button>
          </Note>
        )}
        <div className="stack">
          <button
            type="submit"
            className={interview ? "button" : "button primary"}
            disabled={busy || !options.status.key}
          >
            {interview ? "Write a new set of questions" : "Write my questions"}
          </button>
          {!options.status.memory && (
            <p className="small muted">
              The question memory is off, so a question from an earlier interview can come back.
            </p>
          )}
        </div>
      </form>
      <section className="panel stack" aria-label="Your questions" ref={panel}>
        <h2>Your questions</h2>
        <TaskStatus task={task} onRetry={interview && !changed ? () => void open() : write} />
        {interview ? (
          <>
            {interview.notes?.map((note) => (
              <p key={note} className="muted">
                {note}
              </p>
            ))}
            <ol className="questions">
              {interview.questions.map((question) => (
                <li key={question}>
                  <span>{question}</span>
                </li>
              ))}
            </ol>
            {changed && (
              <Note kind="warning">
                <p>You changed the setup after these were written. Write a new set to use it.</p>
              </Note>
            )}
            <div className="row">
              <button
                type="button"
                className="button primary"
                disabled={busy || changed}
                onClick={() => start(false)}
              >
                Start the interview
              </button>
              {canRecord() && canSpeak() && (
                <button
                  type="button"
                  className="button"
                  disabled={busy || changed}
                  onClick={() => start(true)}
                >
                  <Phone size={16} aria-hidden />
                  Start as a call
                </button>
              )}
              <button type="button" className="button quiet" disabled={busy} onClick={startOver}>
                Discard them
              </button>
            </div>
          </>
        ) : (
          !busy && (
            <p className="muted">
              They appear here, so you can read them before you start. In the interview you answer
              one at a time, and each answer is scored from 1 to 5 on correctness, depth,
              communication and structure.
            </p>
          )
        )}
      </section>
    </div>
  );
}
