"use client";

import { Mic, Phone, SendHorizontal, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { transcribe } from "@/lib/api";
import { DRAFT, TASK, sendAnswer } from "@/lib/interview";
import { appendDraft, useStored } from "@/lib/store";
import { describe, useTask } from "@/lib/tasks";
import { canRecord, canSpeak, openMicrophone, record, type Recording } from "@/lib/voice";

const NO_MICROPHONE = "The microphone is not available. Allow it in the browser, or type.";

/** The answer box: type or dictate. The draft survives a page change. */
export function Composer({
  limit = Infinity,
  note,
  onCall,
}: {
  limit?: number;
  note?: string;
  onCall: () => void;
}) {
  const [draft, setDraft] = useStored(DRAFT, "");
  const [recording, setRecording] = useState<Recording | null>(null);
  const [transcribing, setTranscribing] = useState(false);
  const [problem, setProblem] = useState(note);
  const microphone = useRef<MediaStream | null>(null);
  const busy = useTask(TASK).stage !== undefined;
  const release = () => microphone.current?.getTracks().forEach((track) => track.stop());
  // Leaving the page closes the microphone.
  useEffect(() => release, []);

  const start = async () => {
    setProblem(undefined);
    try {
      microphone.current = await openMicrophone();
      setRecording(record(microphone.current));
    } catch {
      setProblem(NO_MICROPHONE);
    }
  };
  const finish = async (running: Recording) => {
    setRecording(null);
    setTranscribing(true);
    const audio = await running.stop();
    release();
    try {
      const text = await transcribe(audio);
      appendDraft(DRAFT, text);
      if (!text) setProblem("I did not hear anything. Check the microphone and try again.");
    } catch (error) {
      setProblem(describe(error).message);
    }
    setTranscribing(false);
  };

  return (
    <form
      className="composer"
      onSubmit={(event) => {
        event.preventDefault();
        void sendAnswer(draft);
      }}
    >
      <div className="composer-box">
        <label className="visually-hidden" htmlFor="answer">
          Your answer
        </label>
        <textarea
          id="answer"
          name="answer"
          autoComplete="off"
          value={draft}
          maxLength={Number.isFinite(limit) ? limit : undefined}
          placeholder="Answer, ask about the question, or say you want to stop…"
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
              event.preventDefault();
              void sendAnswer(draft);
            }
          }}
        />
        <div className="row">
          {canRecord() && (
            <button
              type="button"
              className={recording ? "button live" : "button"}
              onClick={() => void (recording ? finish(recording) : start())}
              disabled={transcribing || busy}
            >
              {recording ? <Square size={16} aria-hidden /> : <Mic size={16} aria-hidden />}
              {recording ? "Stop and write it down" : "Dictate"}
            </button>
          )}
          {canRecord() && canSpeak() && !recording && (
            <button
              type="button"
              className="button"
              onClick={onCall}
              title="Switch to a call"
              disabled={transcribing || busy}
            >
              <Phone size={16} aria-hidden />
              Call
            </button>
          )}
          {draft.length > limit * 0.8 && (
            <span className="small muted numbers">
              {draft.length} of {limit}
            </span>
          )}
          <button
            type="submit"
            className="button primary send"
            title="Ctrl or Command + Enter"
            disabled={busy || !draft.trim() || recording !== null || transcribing}
          >
            <SendHorizontal size={16} aria-hidden />
            Send
          </button>
        </div>
        <div role="status" className="small muted">
          {transcribing ? "Writing down what you said…" : problem}
        </div>
      </div>
    </form>
  );
}
