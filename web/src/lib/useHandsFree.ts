import { useEffect, useEffectEvent, useState } from "react";
import { transcribe } from "./api";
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

/**
 * One spoken turn: read the question aloud, listen, and hand over the transcript.
 *
 * Both sides can interrupt. Talking over the interviewer silences it at once, and an answer
 * longer than two and a half minutes is cut off, as a real interviewer would.
 */
export function useHandsFree(
  turn: { key: string; text: string } | null,
  on: {
    onAnswer: (text: string) => void;
    onProblem: (message: string) => void;
    onLevel: (level: number) => void;
  },
): Phase | null {
  const [phase, setPhase] = useState<Phase>("connecting");
  const answered = useEffectEvent(on.onAnswer);
  const failed = useEffectEvent(on.onProblem);
  const showLevel = useEffectEvent(on.onLevel);
  const key = turn?.key ?? null;
  const question = turn?.text ?? "";

  useEffect(() => {
    if (key === null) return;
    let over = false;
    let left = false;
    let microphone: MediaStream | undefined;
    let recording: Recording | undefined;
    let stopWatching = () => {};
    const release = () => {
      stopWatching();
      stopWatching = () => {};
      microphone?.getTracks().forEach((track) => track.stop());
      showLevel(0);
    };

    const finish = async (done: Recording, interrupted: boolean) => {
      over = true;
      setPhase("transcribing");
      const audio = await done.stop();
      release();
      if (left) return;
      if (interrupted) void speak(INTERRUPTION);
      try {
        const text = (await transcribe(audio)).trim();
        if (left) return;
        setPhase("done");
        answered(text);
      } catch (error) {
        if (!left) failed(describe(error).message);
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
      let talkingSince: number | null = null;
      stopWatching = watchLevel(microphone, (loudness, now) => {
        if (over) return;
        showLevel(Math.min(1, loudness * 8));
        const change = heard(loudness, now);
        if (change === "start") {
          stopSpeaking();
          recording ??= record(microphone!);
          talkingSince ??= now;
          setPhase("recording");
        }
        if (talkingSince === null || !recording) return;
        const tooLong = now - talkingSince > LONG_ANSWER_MS;
        if (change === "end" || tooLong) void finish(recording, tooLong);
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
      setPhase("connecting");
    };
  }, [key, question]);

  return turn ? phase : null;
}
