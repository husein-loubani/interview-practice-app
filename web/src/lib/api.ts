/** Calls to the server, with every failure turned into something a person can act on. */

export type ErrorKind = "retry" | "conflict" | "document" | "gone" | "invalid";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly kind: ErrorKind = "retry",
  ) {
    super(message);
  }
}

export const OFFLINE = "The connection to the server was lost. Your text is kept.";
const KINDS: Record<number, ErrorKind> = {
  409: "conflict",
  410: "gone",
  413: "invalid",
  422: "invalid",
};

async function request(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, init);
  } catch {
    throw new ApiError(OFFLINE);
  }
  if (response.ok) return response;
  let detail: unknown;
  try {
    detail = (await response.json()).detail;
  } catch {
    detail = undefined;
  }
  // The page server answers 500 in plain text when the API behind it is not running.
  const message = typeof detail === "string" ? detail : "The server is not answering. Try again.";
  throw new ApiError(message, KINDS[response.status]);
}

function withBody(method: string, body?: unknown): RequestInit {
  if (body === undefined) return { method };
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export async function getJson<T>(path: string): Promise<T> {
  return (await request(path)).json();
}

export async function sendJson<T>(
  method: "POST" | "PUT",
  path: string,
  body?: unknown,
): Promise<T> {
  return (await request(path, withBody(method, body))).json();
}

export async function remove(path: string): Promise<void> {
  await request(path, { method: "DELETE" });
}

export async function transcribe(audio: Blob): Promise<string> {
  const init = {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: audio,
  };
  return (await (await request("/transcribe", init)).json()).text;
}

type StreamEvent =
  | { event: "progress"; stage: string }
  | { event: "result"; data: unknown }
  | { event: "error"; kind: ErrorKind; message: string };

/** A long request: reports each stage, then resolves with the result. */
export async function run<T>(
  path: string,
  body: unknown,
  onStage: (stage: string) => void,
): Promise<T> {
  const response = await request(path, withBody("POST", body));
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop()!;
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line) as StreamEvent;
        if (event.event === "progress") onStage(event.stage);
        else if (event.event === "result") return event.data as T;
        else throw new ApiError(event.message, event.kind);
      }
    }
  } catch (error) {
    if (error instanceof ApiError) throw error;
  }
  throw new ApiError(OFFLINE);
}
