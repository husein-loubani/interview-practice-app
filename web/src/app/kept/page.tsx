"use client";

import { Trash2 } from "lucide-react";
import { useState } from "react";
import { Feedback } from "@/components/Feedback";
import { DeveloperOnly } from "@/components/Lab";
import { Markdown, Note, TextField } from "@/components/ui";
import { remove, sendJson } from "@/lib/api";
import { describe } from "@/lib/tasks";
import type { KeptInterview } from "@/lib/types";
import { useLoaded } from "@/lib/useLoaded";

function TurnNote({ interview, turn, saved }: { interview: string; turn: number; saved: string }) {
  const [text, setText] = useState(saved);
  const [status, setStatus] = useState("");
  return (
    <div
      onBlur={async () => {
        try {
          await sendJson("PUT", `/developer/interviews/${interview}/notes`, { turn, text });
          setStatus("Saved.");
        } catch (error) {
          setStatus(`Not saved: ${describe(error).message}`);
        }
      }}
    >
      <TextField
        label="What went wrong here?"
        rows={2}
        value={text}
        onChange={(value) => {
          setText(value);
          setStatus("");
        }}
        limit={2000}
      />
      <span className="small muted" role="status">
        {status}
      </span>
    </div>
  );
}

function Interviews() {
  const { data, problem, setData } = useLoaded<KeptInterview[]>("/developer/interviews");
  const [asking, setAsking] = useState<string | null>(null);
  const [failed, setFailed] = useState("");
  if (problem) {
    return (
      <Note kind="problem">
        <p>{problem}</p>
      </Note>
    );
  }
  if (data?.length === 0) {
    return (
      <p>
        No interview is kept yet. Tick &quot;Keep this interview on this server&quot; before a mock
        interview, and it appears here after the first answer.
      </p>
    );
  }
  const erase = async (id: string) => {
    try {
      await remove(`/developer/interviews/${id}`);
      setData(data!.filter((interview) => interview.id !== id));
      setFailed("");
    } catch (error) {
      setFailed(describe(error).message);
    }
    setAsking(null);
  };
  return (
    <div className="stack">
      {failed && (
        <Note kind="problem">
          <p>{failed}</p>
        </Note>
      )}
      {data?.map(({ id, kept_at, content, notes }) => {
        const written = Object.values(notes).filter(Boolean).length;
        return (
          <details key={id} className="panel">
            <summary>
              {content.track}, {new Date(kept_at).toLocaleString()}
              <span className="muted">
                {" "}
                ({written === 1 ? "1 note" : `${written} notes`}, {content.model_id})
              </span>
            </summary>
            <div className="stack-lg">
              {content.transcript.map((message, turn) =>
                message.role === "candidate" ? (
                  <article key={turn} className="turn candidate">
                    <span className="small muted">Candidate</span>
                    <p>{message.text}</p>
                  </article>
                ) : (
                  <article key={turn} className="turn">
                    {message.assessment && (
                      <Feedback assessment={message.assessment} checks={message.fact_checks} />
                    )}
                    <div className="reply">
                      <Markdown text={message.text} />
                    </div>
                    <TurnNote interview={id} turn={turn} saved={notes[turn] ?? ""} />
                  </article>
                ),
              )}
              {asking === id ? (
                <div className="row">
                  <span>Delete this interview for good?</span>
                  <button type="button" className="button live" onClick={() => void erase(id)}>
                    Delete it
                  </button>
                  <button type="button" className="button" onClick={() => setAsking(null)}>
                    Keep it
                  </button>
                </div>
              ) : (
                <div>
                  <button type="button" className="button quiet" onClick={() => setAsking(id)}>
                    <Trash2 size={16} aria-hidden />
                    Delete
                  </button>
                </div>
              )}
            </div>
          </details>
        );
      })}
    </div>
  );
}

export default function KeptInterviews() {
  return (
    <DeveloperOnly
      title="Kept interviews"
      intro="Read the interviews people agreed to keep, and note what went wrong in each turn. The notes become new test cases."
    >
      <Interviews />
    </DeveloperOnly>
  );
}
