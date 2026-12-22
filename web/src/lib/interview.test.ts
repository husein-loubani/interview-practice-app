import { afterEach, beforeEach, expect, test, vi } from "vitest";
import {
  DRAFT,
  INTERVIEW,
  NOTICE,
  PENDING,
  TASK,
  editAnswer,
  restore,
  retryAnswer,
  sendAnswer,
  startOver,
  type Pending,
} from "./interview";
import { forgetLoaded, readStored, writeStored } from "./store";
import type { Interview } from "./types";
import { anInterview, server } from "@/test/server";

const pending = () => readStored<Pending | null>(PENDING, null);
const interview = () => readStored<Interview | null>(INTERVIEW, null);
const answered = anInterview({
  current: 1,
  transcript: [
    ...anInterview().transcript,
    { role: "candidate", text: "My answer", kind: "answer" },
    { role: "interviewer", text: "Next one.", kind: "question" },
  ],
});

beforeEach(() => {
  sessionStorage.clear();
  forgetLoaded();
  writeStored(INTERVIEW, anInterview());
});
afterEach(() => vi.unstubAllGlobals());

test("a failed answer is kept, and trying again sends the same one", async () => {
  const api = server([{ error: "retry", message: "The model is busy." }, { result: answered }]);
  await sendAnswer("My answer");
  expect(pending()?.text).toBe("My answer");
  expect(readStored(`task:${TASK}`, {})).toEqual({
    error: { message: "The model is busy.", kind: "retry" },
  });
  await retryAnswer();
  const [first, second] = api.bodies();
  // The server scores a request id once, so a retry can never count twice.
  expect(second).toEqual(first);
  expect(first).toMatchObject({ text: "My answer", version: 1 });
  expect(pending()).toBeNull();
  expect(interview()?.current).toBe(1);
});

test("editing a failed answer puts it back before what was typed since", async () => {
  server([{ error: "retry", message: "The model is busy." }]);
  await sendAnswer("My answer");
  writeStored(DRAFT, "One more thing.");
  editAnswer();
  expect(readStored(DRAFT, "")).toBe("My answer\n\nOne more thing.");
  expect(pending()).toBeNull();
});

test("an answer to an outdated question returns to the editor", async () => {
  server([
    { error: "conflict", message: "The interview has moved on in another tab." },
    { json: answered },
  ]);
  await sendAnswer("My answer");
  expect(readStored(DRAFT, "")).toBe("My answer");
  expect(interview()?.current).toBe(1);
  expect(readStored(NOTICE, "")).toBe("The interview has moved on in another tab.");
});

test("an expired interview goes back to the setup and keeps the text", async () => {
  const gone = { status: 410, json: { detail: "This interview has expired." } };
  server([gone, gone]);
  await sendAnswer("My answer");
  expect(interview()).toBeNull();
  expect(readStored(DRAFT, "")).toBe("My answer");
});

test("a reload in the middle of an answer sends it again by itself", async () => {
  writeStored(PENDING, { request_id: "a1", version: 1, text: "My answer" });
  forgetLoaded();
  const api = server([{ json: anInterview() }, { result: answered }]);
  await restore();
  expect(api.bodies().at(-1)).toMatchObject({ request_id: "a1" });
  expect(interview()?.current).toBe(1);
});

test("an empty answer is not sent, and a second one does not replace the first", async () => {
  const api = server([{ error: "retry", message: "The model is busy." }]);
  await sendAnswer("  \n ");
  await Promise.all([sendAnswer("My answer"), sendAnswer("Something else")]);
  expect(api.calls()).toHaveLength(1);
  expect(pending()?.request_id).toBe(api.bodies()[0].request_id);
});

test("a new interview clears the old one, its draft and its errors", () => {
  server([{ json: {} }]);
  writeStored(DRAFT, "old");
  startOver();
  expect([interview(), pending(), readStored(DRAFT, "")]).toEqual([null, null, ""]);
});
