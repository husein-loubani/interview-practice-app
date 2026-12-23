"use client";

import { Download, Volume2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import {
  CALL,
  NOTICE,
  PENDING,
  TASK,
  editAnswer,
  end,
  resume,
  retryAnswer,
  setCall,
  startOver,
  writeReport,
  type Pending,
} from "@/lib/interview";
import { useStored } from "@/lib/store";
import { useTask } from "@/lib/tasks";
import type { Interview, InterviewerMessage, Message, Report } from "@/lib/types";
import { canSpeak, speak } from "@/lib/voice";
import { Call } from "./Call";
import { Composer } from "./Composer";
import { Feedback } from "./Feedback";
import { Portrait } from "./Portrait";
import { Markdown, Note, Score, TaskStatus, capitalize, download } from "./ui";

function Turn({ message, latest }: { message: Message; latest: boolean }) {
  if (message.role === "candidate") {
    return (
      <article className="turn candidate">
        <span className="small muted">You</span>
        <p>{message.text}</p>
      </article>
    );
  }
  return (
    <article className={latest ? "turn latest" : "turn"}>
      {message.assessment && (
        <Feedback assessment={message.assessment} checks={message.fact_checks} />
      )}
      <div className="reply">
        <Markdown text={message.text} />
      </div>
      {message.fallback_from && (
        <p className="small muted">
          Another model took over here, because the first one declined. Your scores are kept.
        </p>
      )}
      {latest && canSpeak() && (
        <div>
          <button type="button" className="button quiet" onClick={() => void speak(message.text)}>
            <Volume2 size={16} aria-hidden />
            Read it to me
          </button>
        </div>
      )}
    </article>
  );
}

const LEAVE = "Start over? Your answers and scores of this interview will be deleted.";

const scored = (interview: Interview) =>
  interview.transcript.flatMap((message) =>
    message.role === "interviewer" && message.assessment ? [message.assessment] : [],
  );

function ScoreSheet({ interview, busy }: { interview: Interview; busy: boolean }) {
  const scores = scored(interview);
  const asking = interview.status === "asking";
  return (
    <aside className="sheet" aria-label="Your scores">
      <h2>Your scores</h2>
      <ol>
        {Array.from({ length: interview.total }, (_, index) => {
          const score = scores[index];
          const now = asking && index === interview.current;
          return (
            <li
              key={index}
              className={now ? "now" : undefined}
              aria-current={now ? "step" : undefined}
            >
              Question {index + 1}
              {score ? (
                <Score value={score.overall} />
              ) : (
                now && <span className="small muted">now</span>
              )}
            </li>
          );
        })}
      </ol>
      <div className="row">
        {asking && (
          <button type="button" className="button" disabled={busy} onClick={() => void end()}>
            Stop here
          </button>
        )}
        <button
          type="button"
          className="button quiet"
          disabled={busy}
          onClick={() => {
            if (!scores.length || confirm(LEAVE)) startOver();
          }}
        >
          New interview
        </button>
      </div>
      <p className="small muted numbers">Cost so far: ${interview.spend_usd.toFixed(3)}</p>
    </aside>
  );
}

function ReportView({ report }: { report: Report }) {
  const lists = [
    { title: "Work on first", items: report.priorities, ordered: true },
    { title: "What went well", items: report.strengths, ordered: false },
    { title: "Study plan", items: report.study_plan, ordered: true },
  ];
  return (
    <section className="panel stack-lg" aria-label="Your report">
      <div className="stack">
        <div className="row">
          <h2>Your report</h2>
          <Score value={report.overall} />
          <span className="small muted numbers">
            {Object.entries(report.dimension_averages)
              .map(([name, value]) => `${capitalize(name)} ${value.toFixed(1)}`)
              .join(", ")}
          </span>
        </div>
        <p>{report.verdict}</p>
      </div>
      {lists.map(({ title, items, ordered }) => {
        const List = ordered ? "ol" : "ul";
        return (
          items.length > 0 && (
            <div key={title} className="stack">
              <h3>{title}</h3>
              <List>
                {items.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </List>
            </div>
          )
        );
      })}
      <div>
        <button
          type="button"
          className="button"
          onClick={() => download("interview_report.md", report.markdown)}
        >
          <Download size={16} aria-hidden />
          Download the report
        </button>
      </div>
    </section>
  );
}

function Finished({ interview, busy }: { interview: Interview; busy: boolean }) {
  const answers = scored(interview).length;
  return (
    <div className="stack">
      {interview.report && <ReportView report={interview.report} />}
      {!interview.report && !busy && (
        <p>
          {answers
            ? `The interview is over. The report covers the ${answers === 1 ? "answer" : `${answers} answers`} you gave.`
            : "The interview ended before an answer was scored, so there is nothing to report."}
        </p>
      )}
      <div className="row">
        {!interview.report && answers > 0 && (
          <button
            type="button"
            className="button primary"
            disabled={busy}
            onClick={() => void writeReport()}
          >
            Write my report
          </button>
        )}
        {interview.can_resume && (
          <button type="button" className="button" disabled={busy} onClick={() => void resume()}>
            Continue the interview
          </button>
        )}
      </div>
    </div>
  );
}

export function InterviewRoom({ interview, limit }: { interview: Interview; limit?: number }) {
  const task = useTask(TASK);
  const [pending] = useStored<Pending | null>(PENDING, null);
  const [notice] = useStored<string | null>(NOTICE, null);
  const [talking] = useStored(CALL, false);
  const [callProblem, setCallProblem] = useState<string>();
  const busy = task.stage !== undefined;
  const asking = interview.status === "asking";
  const messages = interview.transcript;
  const last = messages.findLast(
    (item): item is InterviewerMessage => item.role === "interviewer",
  )!;

  const bottom = useRef<HTMLDivElement>(null);
  const seen = useRef(0);
  useEffect(() => {
    const first = seen.current === 0;
    if (messages.length === seen.current && !pending) return;
    seen.current = messages.length;
    if (messages.length === 1 && !pending) {
      scrollTo(0, 0);
      return;
    }
    const calm = first || matchMedia("(prefers-reduced-motion: reduce)").matches;
    // A new reply is read from its top, below the answer it belongs to.
    bottom.current?.scrollIntoView({ block: "start", behavior: calm ? "auto" : "smooth" });
  }, [messages.length, pending]);

  const status = (
    <>
      <TaskStatus task={task} onRetry={() => void (pending ? retryAnswer() : writeReport())}>
        {pending && (
          <button type="button" className="button quiet" onClick={editAnswer}>
            Edit my answer
          </button>
        )}
      </TaskStatus>
      {notice && (
        <Note kind="warning">
          <p>{notice}</p>
        </Note>
      )}
    </>
  );

  if (talking && asking) {
    return (
      <div className="interview">
        <div className="stack-lg">
          <Call
            interview={interview.id}
            persona={interview.persona}
            turn={{ key: messages.length, text: last.text }}
            onLeave={(problem) => {
              setCallProblem(problem);
              setCall(false);
            }}
          />
          {!busy && status}
          <Turn key={messages.length} message={last} latest={false} />
        </div>
        <ScoreSheet interview={interview} busy={busy} />
      </div>
    );
  }
  return (
    <div className="interview">
      <div className="stack-lg">
        <div className="interviewer">
          <Portrait persona={interview.persona} size={64} />
          <div>
            <h1 style={{ fontSize: "1.25rem" }}>{capitalize(interview.persona)} interviewer</h1>
            <div className="muted">{interview.track}</div>
          </div>
        </div>
        {messages.map((message, index) => {
          const latest = message === last;
          return (
            <div
              key={index}
              ref={latest && !pending ? bottom : undefined}
              style={{ scrollMarginTop: "1.5rem" }}
            >
              <Turn message={message} latest={latest} />
            </div>
          );
        })}
        {pending && (
          <div ref={bottom} style={{ scrollMarginTop: "1.5rem" }}>
            <Turn
              message={{ role: "candidate", text: pending.text, kind: "pending" }}
              latest={false}
            />
          </div>
        )}
        {status}
        {asking ? (
          <Composer limit={limit} note={callProblem} onCall={() => setCall(true)} />
        ) : (
          <Finished interview={interview} busy={busy} />
        )}
      </div>
      <ScoreSheet interview={interview} busy={busy} />
    </div>
  );
}
