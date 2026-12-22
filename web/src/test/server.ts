import { vi } from "vitest";
import type { Interview } from "@/lib/types";

type Reply =
  { result: unknown } | { error: string; message: string } | { json: unknown; status?: number };

/** Answers each request with the next reply, and records what was sent. */
export function server(replies: Reply[]) {
  const queue = [...replies];
  const fetch = vi.fn<(path: string, init?: RequestInit) => Promise<Response>>(async () => {
    const reply = queue.shift();
    if (!reply) throw new TypeError("No reply left");
    if ("json" in reply) return Response.json(reply.json, { status: reply.status ?? 200 });
    const event =
      "result" in reply
        ? { event: "result", data: reply.result }
        : { event: "error", kind: reply.error, message: reply.message };
    return new Response(JSON.stringify(event) + "\n");
  });
  vi.stubGlobal("fetch", fetch);
  return {
    calls: () => fetch.mock.calls.map(([path]) => path),
    bodies: () =>
      fetch.mock.calls.flatMap(([, init]) => (init?.body ? [JSON.parse(String(init.body))] : [])),
  };
}

export const anInterview = (changes: Partial<Interview> = {}): Interview => ({
  id: "i1",
  status: "asking",
  can_resume: false,
  current: 0,
  questions: ["What is recall at k?", "Why rerank?"],
  total: 2,
  transcript: [{ role: "interviewer", text: "What is recall at k?", kind: "question" }],
  report: null,
  spend_usd: 0.01,
  track: "rag_and_retrieval",
  persona: "neutral",
  share: false,
  ...changes,
});
