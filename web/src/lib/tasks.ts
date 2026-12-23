import { ApiError, run, type ErrorKind } from "./api";
import { readStored, useStored, writeStored } from "./store";

/** A running or failed request. It is not kept over a reload; its result and inputs are. */
export interface Task {
  stage?: string;
  error?: { message: string; kind: ErrorKind };
}

const IDLE: Task = {};

export const STAGES: Record<string, string> = {
  checking_documents: "Checking the text you pasted",
  writing_questions: "Writing your questions",
  reviewing_points: "Checking the scoring notes",
  opening: "Your interviewer is joining",
  reading: "Reading your message",
  assessing: "Assessing your answer",
  checking_facts: "Looking up the corrections",
  writing: "Writing",
  writing_report: "Writing your report",
};

export function useTask(name: string): Task {
  return useStored<Task>(`task:${name}`, IDLE)[0];
}

export function setTask(name: string, task: Task): void {
  writeStored(`task:${name}`, task, { keep: false });
}

export function isRunning(name: string): boolean {
  return readStored<Task>(`task:${name}`, IDLE).stage !== undefined;
}

/** Runs one request under a name. Returns undefined when it failed; the task says why. */
export async function runTask<T>(
  name: string,
  path: string,
  body?: unknown,
): Promise<T | undefined> {
  if (isRunning(name)) return undefined;
  setTask(name, { stage: "" });
  try {
    const result = await run<T>(path, body, (stage) => setTask(name, { stage }));
    setTask(name, IDLE);
    return result;
  } catch (error) {
    setTask(name, { error: describe(error) });
    return undefined;
  }
}

export function describe(error: unknown): { message: string; kind: ErrorKind } {
  if (error instanceof ApiError) return { message: error.message, kind: error.kind };
  return { message: "Something went wrong in the page. Try again.", kind: "retry" };
}
