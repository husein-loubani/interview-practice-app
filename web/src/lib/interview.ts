import { getJson, sendJson } from "./api";
import { readStored, writeStored } from "./store";
import { describe, isRunning, runTask, setTask } from "./tasks";
import type { DeveloperChoices, Interview, Setup } from "./types";

/** An answer on its way. It keeps its id, so sending it again can never score it twice. */
export interface Pending {
  request_id: string;
  version: number;
  text: string;
}

export const INTERVIEW = "interview";
export const DRAFT = "answer";
export const PENDING = "pending";
export const NOTICE = "interview-notice";
export const DEVELOPER = "developer-choices";
export const TASK = "interview";
/** Whether the interview runs as a call. Kept in memory only: a reload must not open the
 * microphone by itself. */
export const CALL = "call";
export const setCall = (on: boolean) => writeStored(CALL, on, { keep: false });

export const current = () => readStored<Interview | null>(INTERVIEW, null);
const save = (interview: Interview | null) => writeStored(INTERVIEW, interview);
const notice = (text: string | null) => writeStored(NOTICE, text);

export function newId(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export async function prepare(setup: Setup): Promise<void> {
  const developer = readStored<DeveloperChoices | null>(DEVELOPER, null);
  notice(null);
  const interview = await runTask<Interview>(TASK, "/interviews", { ...setup, developer });
  if (interview) save(interview);
}

export async function open(): Promise<void> {
  const interview = await runTask<Interview>(TASK, `/interviews/${current()!.id}/open`);
  if (interview) save(interview);
  else await recover();
}

export async function sendAnswer(text: string): Promise<void> {
  const interview = current();
  if (!interview || isRunning(TASK) || !text.trim()) return;
  const pending = { request_id: newId(), version: interview.transcript.length, text };
  writeStored<Pending>(PENDING, pending);
  writeStored(DRAFT, "");
  await retryAnswer();
}

/** Sends the kept answer, for the first time or again. */
export async function retryAnswer(): Promise<void> {
  const interview = current();
  const pending = readStored<Pending | null>(PENDING, null);
  if (!interview || !pending) return;
  notice(null);
  const next = await runTask<Interview>(TASK, `/interviews/${interview.id}/answers`, pending);
  if (next) {
    writeStored(PENDING, null);
    save(next);
  } else {
    await recover();
  }
}

/** Puts the kept answer back into the editor. */
export function editAnswer(): void {
  const pending = readStored<Pending | null>(PENDING, null);
  if (!pending) return;
  const draft = readStored(DRAFT, "");
  writeStored(DRAFT, [pending.text, draft].filter(Boolean).join("\n\n"));
  writeStored(PENDING, null);
  setTask(TASK, {});
}

/** After a refusal that sending again cannot fix, show the server's state and keep the text. */
async function recover(): Promise<void> {
  const error = readStored<{ error?: { kind: string; message: string } }>(`task:${TASK}`, {}).error;
  if (error?.kind !== "conflict" && error?.kind !== "gone") return;
  editAnswer();
  setTask(TASK, {});
  notice(error.message);
  await refresh();
}

/** The interview as the server knows it, after a reload or a change in another tab. */
export async function refresh(): Promise<void> {
  const interview = current();
  if (!interview) return;
  try {
    save(await getJson<Interview>(`/interviews/${interview.id}`));
  } catch (error) {
    const { kind, message } = describe(error);
    if (kind === "gone") {
      editAnswer();
      save(null);
    }
    notice(message);
  }
}

/** On page load: pick up the interview, and the answer that was on its way. */
export async function restore(): Promise<void> {
  if (!current() || isRunning(TASK)) return;
  await refresh();
  if (current() && readStored<Pending | null>(PENDING, null)) await retryAnswer();
}

async function change(action: "end" | "resume"): Promise<void> {
  try {
    save(await sendJson<Interview>("POST", `/interviews/${current()!.id}/${action}`));
    setTask(TASK, {});
  } catch (error) {
    notice(describe(error).message);
    await refresh();
  }
}

export const end = () => change("end");
export const resume = () => change("resume");

export async function writeReport(): Promise<void> {
  const interview = await runTask<Interview>(TASK, `/interviews/${current()!.id}/report`);
  if (interview) save(interview);
  else await recover();
}

/** Back to the setup page. The setup itself is kept. */
export function startOver(): void {
  const interview = current();
  // Freeing the memory early is a courtesy; the server drops idle interviews by itself.
  if (interview) fetch(`/api/interviews/${interview.id}`, { method: "DELETE" }).catch(() => {});
  save(null);
  writeStored(PENDING, null);
  writeStored(DRAFT, "");
  notice(null);
  setTask(TASK, {});
}
