import { useEffect, useEffectEvent, useState } from "react";
import { listen } from "./api";
import { newId } from "./interview";
import { describe } from "./tasks";
import {
  LONG_ANSWER_MS,
  createTurnDetector,
  openMicrophone,
  record,
  speak,
  stopSpeaking,
  watchLevel,
  type Recording,
} from "./voice";

export type Phase = "connecting" | "speaking" | "listening" | "recording" | "transcribing" | "done";
export const INTERRUPTION = "Let me stop you there. That gives me enough for this question.";
/** While the candidate talks, the recording so far is sent this often. */
const LISTEN_EVERY_MS = 6000;
/** After the interviewer cut in, a pause to think is fine; this much silence ends the answer. */
const NOTHING_MORE_MS = 12_000;

/** What was just said, shown as a caption. */
export interface Caption {
  speaker: "candidate" | "interviewer";
  text: string;
}

/**
 * One spoken turn: read the question aloud, listen, and hand over the transcript.
 *
 * Both sides can interrupt. Talking over the interviewer silences it at once. The interviewer
 * hears the answer while it is given: it leads the candidate back when they leave the question,
 * and stops an answer that goes round in circles or lasts longer than two and a half minutes.
 */
export function useHandsFree(
  turn: { interview: string; key: string; text: string } | null,
  on: {
    onAnswer: (text: string) => void;
    onProblem: (message: string) => void;
    onLevel: (level: number) => void;
    onCaption: (caption: Caption | null) => void;
  },
): Phase | null {
  const [phase, setPhase] = useState<Phase>("connecting");
  const answered = useEffectEvent(on.onAnswer);
  const failed = useEffectEvent(on.onProblem);
  const showLevel = useEffectEvent(on.onLevel);
  const showCaption = useEffectEvent(on.onCaption);
  const interview = turn?.interview ?? "";
  const key = turn?.key ?? null;
  const question = turn?.text ?? "";

  useEffect(() => {
    if (key === null) return;
    const answerId = newId();
    let over = false;
    let left = false;
    let microphone: MediaStream | undefined;
    let recording: Recording | undefined;
    let talking = false;
    let cuttingIn = false;
    // The candidate was led back to the question and has not started again yet.
    let mayThink = false;
    let talkingSince: number | null = null;
    let quietSince: number | null = null;
    let nextCheck = 0;
    let checking = false;
    let stopWatching = () => {};
    const release = () => {
      stopWatching();
      stopWatching = () => {};
      microphone?.getTracks().forEach((track) => track.stop());
      showLevel(0);
    };

    const finish = async (done: Recording, goodbye?: string) => {
      over = true;
      setPhase("transcribing");
      const audio = await done.stop();
      release();
      if (left) return;
      if (goodbye) {
        showCaption({ speaker: "interviewer", text: goodbye });
        void speak(goodbye);
      }
      try {
        const { text } = await listen(interview, answerId, audio, true);
        if (left) return;
        setPhase("done");
        showCaption(null);
        answered((text ?? "").trim());
      } catch (error) {
        if (!left) failed(describe(error).message);
      }
    };

    /** Says something in the middle of an answer, then goes on listening to the same answer. */
    const cutIn = async (during: Recording, sentence: string) => {
      cuttingIn = true;
      during.pause();
      setPhase("speaking");
      showCaption({ speaker: "interviewer", text: sentence });
      await speak(sentence);
      if (left || over) return;
      during.resume();
      cuttingIn = false;
      mayThink = true;
      quietSince = talking ? null : performance.now();
      setPhase(talking ? "recording" : "listening");
    };

    const check = async (during: Recording) => {
      checking = true;
      try {
        const heard = await listen(interview, answerId, during.soFar(), false);
        if (left || over) return;
        if (heard.text) showCaption({ speaker: "candidate", text: heard.text });
        if (heard.action === "stop") void finish(during, heard.say ?? INTERRUPTION);
        else if (heard.action === "steer" && heard.say) void cutIn(during, heard.say);
      } catch {
        // Listening along is an extra. The whole answer is still sent when it ends.
      } finally {
        checking = false;
        nextCheck = performance.now() + LISTEN_EVERY_MS;
      }
    };

    const begin = async () => {
      try {
        microphone = await openMicrophone();
      } catch {
        if (!left) failed("The microphone is not available. Allow it in the browser, or type.");
        return;
      }
      if (left) return release();
      const heard = createTurnDetector();
      stopWatching = watchLevel(microphone, (loudness, now) => {
        if (over) return;
        showLevel(Math.min(1, loudness * 8));
        const change = heard(loudness, now);
        if (change) talking = change === "start";
        if (change === "start") {
          stopSpeaking();
          quietSince = null;
          if (!cuttingIn) mayThink = false;
          recording ??= record(microphone!);
          if (talkingSince === null) {
            talkingSince = now;
            nextCheck = now + LISTEN_EVERY_MS;
          }
          if (!cuttingIn) setPhase("recording");
        }
        if (talkingSince === null || !recording || cuttingIn) return;
        if (now - talkingSince > LONG_ANSWER_MS) return void finish(recording, INTERRUPTION);
        const nothingMore = quietSince !== null && now - quietSince > NOTHING_MORE_MS;
        if (nothingMore || (change === "end" && !mayThink)) return void finish(recording);
        if (change === "end") {
          quietSince = now;
          setPhase("listening");
        }
        if (talking && !checking && now > nextCheck) void check(recording);
      });
      setPhase("speaking");
      await speak(question);
      if (left || over || recording) return;
      // Recording before the first word keeps its beginning.
      recording = record(microphone);
      setPhase("listening");
    };
    void begin();

    return () => {
      over = left = true;
      stopSpeaking();
      release();
      showCaption(null);
      setPhase("connecting");
    };
  }, [interview, key, question]);

  return turn ? phase : null;
}
