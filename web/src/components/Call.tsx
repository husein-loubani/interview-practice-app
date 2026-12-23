"use client";

import { Keyboard, PhoneOff } from "lucide-react";
import { useCallback, useEffect, useEffectEvent, useRef, useState } from "react";
import { DRAFT, TASK, sendAnswer } from "@/lib/interview";
import { appendDraft, useStored } from "@/lib/store";
import { STAGES, useTask } from "@/lib/tasks";
import { useHandsFree, type Caption, type Phase } from "@/lib/useHandsFree";
import { Portrait } from "./Portrait";
import { capitalize } from "./ui";

const SEND_AFTER_S = 5;
const NOT_HEARD = "Sorry, I did not catch that. Could you say it again?";
const PHASES: Record<Phase, string> = {
  connecting: "Connecting the microphone…",
  speaking: "Speaking. Talk any time to interrupt.",
  listening: "Your turn",
  recording: "Listening. Pause when you are done.",
  transcribing: "Writing down what you said…",
  done: "",
};

/** The end of a long text, so the caption keeps its height while someone talks. */
function latest(text: string, words = 28): string {
  const all = text.split(" ");
  return all.length > words ? `… ${all.slice(-words).join(" ")}` : text;
}

function Clock() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => setSeconds((value) => value + 1), 1000);
    return () => clearInterval(timer);
  }, []);
  return (
    <span className="numbers" aria-hidden>
      {Math.floor(seconds / 60)}:{String(seconds % 60).padStart(2, "0")}
    </span>
  );
}

/**
 * The interview as a call: the interviewer talks, listens, and either side can interrupt.
 *
 * What was heard is shown before it is sent, so a wrong transcript never gets scored unseen.
 */
export function Call({
  interview,
  persona,
  turn,
  onLeave,
}: {
  interview: string;
  persona: string;
  turn: { key: number; text: string };
  onLeave: (problem?: string) => void;
}) {
  const [draft] = useStored(DRAFT, "");
  const [attempt, setAttempt] = useState({ turn: turn.key, count: 0 });
  const [countdown, setCountdown] = useState<number | null>(null);
  const [caption, setCaption] = useState<Caption | null>(null);
  const ring = useRef<HTMLSpanElement>(null);
  const task = useTask(TASK);
  const quiet = task.stage !== undefined || task.error !== undefined;
  const again = attempt.turn === turn.key ? attempt.count : 0;

  const phase = useHandsFree(
    quiet ? null : { interview, key: `${turn.key}:${again}`, text: again ? NOT_HEARD : turn.text },
    {
      onAnswer: (text) => {
        appendDraft(DRAFT, text);
        if (text) setCountdown(SEND_AFTER_S);
        else setAttempt({ turn: turn.key, count: again + 1 });
      },
      onProblem: onLeave,
      onCaption: setCaption,
      // Written straight to the element: twenty renders a second would be waste.
      onLevel: useCallback((level: number) => {
        if (ring.current) ring.current.style.opacity = String(0.3 + level * 0.7);
      }, []),
    },
  );

  const send = () => {
    setCountdown(null);
    void sendAnswer(draft);
  };
  const timeIsUp = useEffectEvent(send);
  useEffect(() => {
    if (countdown === null) return;
    const timer = setTimeout(() => {
      if (countdown > 1) setCountdown(countdown - 1);
      else timeIsUp();
    }, 1000);
    return () => clearTimeout(timer);
  }, [countdown]);

  let status = phase ? PHASES[phase] : "";
  if (task.stage !== undefined) status = `${STAGES[task.stage] ?? "Connecting"}…`;
  return (
    <section
      className="call"
      aria-label="Call with the interviewer"
      data-phase={phase ?? "waiting"}
    >
      <Portrait persona={persona} size={640} />
      <span className="call-ring" ref={ring} aria-hidden />
      <h1 className="call-name">{capitalize(persona)} interviewer</h1>
      <div className="call-bar">
        <p className="call-status">
          <span role="status">{status}</span> {phase === "recording" && <Clock />}
        </p>
        {countdown !== null ? (
          <div className="call-heard">
            <span className="small">I heard</span>
            <p>{draft}</p>
          </div>
        ) : caption ? (
          <div className="call-heard call-caption" data-speaker={caption.speaker}>
            <span className="small">{caption.speaker === "candidate" ? "You" : "Interviewer"}</span>
            <p>{caption.speaker === "candidate" ? latest(caption.text) : caption.text}</p>
          </div>
        ) : (
          phase === "listening" && (
            <p className="call-hint">Say “I would like to stop” to finish early.</p>
          )
        )}
        <div className="row call-controls">
          {countdown !== null && (
            <button type="button" className="button primary" onClick={send}>
              Send now ({countdown})
            </button>
          )}
          <button type="button" className="button" onClick={() => onLeave()}>
            {countdown !== null ? (
              <>
                <Keyboard size={16} aria-hidden />
                Edit it first
              </>
            ) : (
              <>
                <PhoneOff size={16} aria-hidden />
                Leave the call
              </>
            )}
          </button>
        </div>
      </div>
    </section>
  );
}
