"use client";

import { useState } from "react";
import { DeveloperOnly, LabTurnResult, ModelSelect, Settings, WithLab } from "@/components/Lab";
import { Check, Note, Select, TaskStatus, TextField } from "@/components/ui";
import { sendJson } from "@/lib/api";
import { DEVELOPER } from "@/lib/interview";
import { useStored } from "@/lib/store";
import { describe, runTask, useTask } from "@/lib/tasks";
import type { DeveloperChoices, Lab, LabResult } from "@/lib/types";

const SAMPLE = {
  question: "How would you decide the chunk size for a RAG system over long manuals?",
  points:
    "context window vs precision; overlap; structure-aware splitting; evaluate on real questions",
  answer:
    "I'd use 10,000-token chunks, because bigger chunks always give better retrieval precision.",
};
interface Prompt {
  prompt: string;
  canary: string;
  /** What it was built from; an edit is dropped when these change. */
  source: string;
}

function Bench({ lab }: { lab: Lab }) {
  const [chosen, choose] = useStored<DeveloperChoices | null>("lab:choices", null);
  const [used, use] = useStored<DeveloperChoices | null>(DEVELOPER, null);
  const [typed, type] = useStored("lab:text", SAMPLE);
  const [prompt, setPrompt] = useStored<Prompt | null>("lab:prompt", null);
  const [result, setResult] = useStored<LabResult | null>("lab:result", null);
  const [problem, setProblem] = useState("");
  const task = useTask("lab");
  const choices = chosen ?? lab.default_choices;
  const saved = used !== null && JSON.stringify(used) === JSON.stringify(choices);
  const body = {
    question: typed.question,
    key_points: typed.points
      .split(";")
      .map((point) => point.trim())
      .filter(Boolean),
    answer: typed.answer,
    choices,
  };
  const source = JSON.stringify([body.question, body.key_points, choices.variant]);
  const edited = prompt?.source === source ? prompt : null;

  const load = async () => {
    try {
      const built = await sendJson<Omit<Prompt, "source">>("POST", "/developer/lab/prompt", body);
      setPrompt({ ...built, source });
      setProblem("");
    } catch (error) {
      setProblem(describe(error).message);
    }
  };
  const run = async () => {
    const next = await runTask<LabResult>("lab", "/developer/lab/turn", {
      ...body,
      system_prompt: edited?.prompt,
      canary: edited?.canary,
    });
    if (next) setResult(next);
  };

  return (
    <div className="split">
      <div className="stack-lg">
        <div className="stack">
          <ModelSelect lab={lab} choices={choices} onChange={choose} />
          <Select
            label="Prompt technique"
            value={choices.variant}
            options={lab.variants}
            onChange={(variant) => choose({ ...choices, variant })}
          />
          <Settings lab={lab} choices={choices} onChange={choose} />
          <Check
            checked={choices.use_guard}
            onChange={(use_guard) => choose({ ...choices, use_guard })}
          >
            Screen every message with the guard
          </Check>
          <div className="row">
            <button type="button" className="button" disabled={saved} onClick={() => use(choices)}>
              {saved ? "Used in the next mock interview" : "Use in the mock interview"}
            </button>
            {used && (
              <button type="button" className="button quiet" onClick={() => use(null)}>
                Back to the normal settings
              </button>
            )}
          </div>
        </div>
        <form
          className="stack"
          onSubmit={(event) => {
            event.preventDefault();
            void run();
          }}
        >
          <h2>Test one answer</h2>
          <TextField
            label="Question"
            value={typed.question}
            onChange={(question) => type({ ...typed, question })}
            limit={4000}
          />
          <TextField
            label="Key points, separated by semicolons"
            rows={3}
            value={typed.points}
            onChange={(points) => type({ ...typed, points })}
            limit={4000}
          />
          <TextField
            label="Candidate's answer"
            rows={4}
            value={typed.answer}
            onChange={(answer) => type({ ...typed, answer })}
            limit={4000}
          />
          {edited ? (
            <TextField
              label="System prompt"
              rows={16}
              value={edited.prompt}
              onChange={(text) => setPrompt({ ...edited, prompt: text })}
              limit={20000}
              hint="Your edits are used until you change the question or the technique."
            />
          ) : (
            <div>
              <button type="button" className="button quiet" onClick={() => void load()}>
                See and edit the system prompt
              </button>
            </div>
          )}
          {problem && <p role="alert">{problem}</p>}
          <div>
            <button
              type="submit"
              className="button primary"
              disabled={task.stage !== undefined || !typed.question.trim() || !typed.answer.trim()}
            >
              Run one turn
            </button>
          </div>
        </form>
      </div>
      <div className="stack-lg">
        <TaskStatus task={task} onRetry={() => void run()} />
        {result && result.missing_clauses.length > 0 && (
          <Note kind="warning">
            <p>This prompt is missing defensive parts: {result.missing_clauses.join(", ")}.</p>
          </Note>
        )}
        {result ? (
          <LabTurnResult result={result} />
        ) : (
          <p className="muted">The reply, the assessment and every model call appear here.</p>
        )}
      </div>
    </div>
  );
}

export default function PromptLab() {
  return (
    <DeveloperOnly
      title="Prompt lab"
      intro="Pick the model, the prompt technique and the settings, then test them on one answer. Candidates never see these controls."
    >
      <WithLab>{(lab) => <Bench lab={lab} />}</WithLab>
    </DeveloperOnly>
  );
}
