import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { listen, type Heard } from "./api";
import { INTERRUPTION, useHandsFree } from "./useHandsFree";
import * as voice from "./voice";

vi.mock("./api", async (original) => ({
  ...(await original<typeof import("./api")>()),
  listen: vi.fn(),
}));
vi.mock("./voice", async (original) => ({
  ...(await original<typeof voice>()),
  openMicrophone: vi.fn(),
  record: vi.fn(),
  speak: vi.fn(),
  stopSpeaking: vi.fn(),
  watchLevel: vi.fn(),
}));

const LOUD = 0.3;
const QUIET = 0.002;
const WAIT: Heard = { text: "so far", action: "wait", say: null };
let clock = 0;
let sample: (level: number, now: number) => void;
let sentenceEnds: () => void;
const recorder = { soFar: vi.fn(), pause: vi.fn(), resume: vi.fn(), stop: vi.fn() };

/** The room sounds like this for a while. */
const hear = (level: number, seconds: number) =>
  act(async () => {
    for (const end = clock + seconds * 1000; clock < end; clock += 50) {
      sample(level, clock);
      await Promise.resolve();
    }
  });

beforeEach(() => {
  clock = 0;
  vi.spyOn(performance, "now").mockImplementation(() => clock);
  vi.mocked(voice.openMicrophone).mockResolvedValue({ getTracks: () => [] } as never);
  vi.mocked(voice.record).mockReturnValue(recorder);
  vi.mocked(voice.speak).mockImplementation(
    () => new Promise((resolve) => (sentenceEnds = resolve)),
  );
  vi.mocked(voice.stopSpeaking).mockImplementation(() => sentenceEnds?.());
  vi.mocked(voice.watchLevel).mockImplementation((_, onLevel) => {
    sample = onLevel;
    return () => {};
  });
  recorder.soFar.mockReturnValue(new Blob(["part"]));
  recorder.stop.mockResolvedValue(new Blob(["all"]));
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.clearAllMocks();
});

async function call(...replies: Heard[]) {
  for (const reply of replies) vi.mocked(listen).mockResolvedValueOnce(reply);
  const on = { onAnswer: vi.fn(), onProblem: vi.fn(), onLevel: vi.fn(), onCaption: vi.fn() };
  const turn = { interview: "i1", key: "1", text: "What is recall?" };
  const hook = renderHook(() => useHandsFree(turn, on));
  await act(async () => {});
  await act(async () => sentenceEnds());
  return { ...hook, ...on };
}

test("the answer is listened to while it is given, and sent whole at the end", async () => {
  const { result, onAnswer, onCaption } = await call(WAIT, WAIT, { ...WAIT, text: "all of it" });
  await hear(LOUD, 14);
  expect(vi.mocked(listen).mock.calls.map((args) => args[3])).toEqual([false, false]);
  expect(onCaption).toHaveBeenCalledWith({ speaker: "candidate", text: "so far" });
  await hear(QUIET, 3);
  expect(vi.mocked(listen).mock.lastCall![3]).toBe(true);
  expect(new Set(vi.mocked(listen).mock.calls.map((args) => args[1])).size).toBe(1);
  expect(onAnswer).toHaveBeenCalledExactlyOnceWith("all of it");
  expect(result.current).toBe("done");
});

test("the interviewer leads back to the question and hears the rest of the answer", async () => {
  const { result, onAnswer } = await call(
    { text: "my holiday", action: "steer", say: "Back to my question." },
    WAIT,
    { ...WAIT, text: "the end" },
  );
  await hear(LOUD, 7);
  expect(voice.speak).toHaveBeenLastCalledWith("Back to my question.");
  expect(result.current).toBe("speaking");
  expect(recorder.pause).toHaveBeenCalledOnce();
  // The candidate falls silent while the interviewer speaks. That does not end the answer.
  await hear(QUIET, 5);
  expect(onAnswer).not.toHaveBeenCalled();
  await act(async () => sentenceEnds());
  expect(recorder.resume).toHaveBeenCalledOnce();
  expect(result.current).toBe("listening");
  await hear(LOUD, 3);
  await hear(QUIET, 3);
  expect(onAnswer).toHaveBeenCalledExactlyOnceWith("the end");
});

test("talking over the interviewer ends the sentence, not the answer", async () => {
  const { result } = await call({ text: "x", action: "steer", say: "Back to my question." });
  await hear(LOUD, 7);
  await hear(QUIET, 3);
  await hear(LOUD, 0.5);
  expect(voice.stopSpeaking).toHaveBeenCalled();
  expect(recorder.resume).toHaveBeenCalledOnce();
  expect(result.current).toBe("recording");
});

test("someone led back to the question gets time to think", async () => {
  const { result, onAnswer } = await call(
    { text: "x", action: "steer", say: "Back to my question." },
    WAIT,
    { ...WAIT, text: "the end" },
  );
  await hear(LOUD, 7);
  await act(async () => sentenceEnds());
  await hear(LOUD, 1);
  await hear(QUIET, 6);
  expect(result.current).toBe("listening");
  await hear(LOUD, 3);
  expect(onAnswer).not.toHaveBeenCalled();
  await hear(QUIET, 3);
  expect(onAnswer).toHaveBeenCalledExactlyOnceWith("the end");
});

test("silence after the interviewer cut in ends the answer", async () => {
  const { onAnswer } = await call(
    { text: "x", action: "steer", say: "Back to my question." },
    { ...WAIT, text: "what there was" },
  );
  await hear(LOUD, 7);
  await hear(QUIET, 4);
  await act(async () => sentenceEnds());
  await hear(QUIET, 11);
  expect(onAnswer).not.toHaveBeenCalled();
  await hear(QUIET, 2);
  expect(onAnswer).toHaveBeenCalledExactlyOnceWith("what there was");
});

test("the interviewer stops an answer that goes round in circles", async () => {
  const { onAnswer } = await call(
    { text: "x", action: "stop", say: "That is enough." },
    { ...WAIT, text: "all of it" },
  );
  await hear(LOUD, 7);
  expect(voice.speak).toHaveBeenLastCalledWith("That is enough.");
  expect(onAnswer).toHaveBeenCalledExactlyOnceWith("all of it");
});

test("without a server that listens, only a very long answer is cut off", async () => {
  const { onAnswer, onProblem } = await call();
  vi.mocked(listen).mockImplementation(async (_i, _a, _b, finished) => {
    if (!finished) throw new Error("busy");
    return { ...WAIT, text: "all of it" };
  });
  await hear(LOUD, 140);
  expect(onAnswer).not.toHaveBeenCalled();
  await hear(LOUD, 12);
  expect(voice.speak).toHaveBeenLastCalledWith(INTERRUPTION);
  expect(onAnswer).toHaveBeenCalledExactlyOnceWith("all of it");
  expect(onProblem).not.toHaveBeenCalled();
});
