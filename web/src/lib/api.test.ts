import { afterEach, expect, test, vi } from "vitest";
import { ApiError, OFFLINE, getJson, run, sendJson } from "./api";

const lines = (...events: object[]) => events.map((event) => JSON.stringify(event) + "\n").join("");

/** A streamed reply cut into pieces at arbitrary places, as a network does. */
function streamed(body: string, size = 7): Response {
  const bytes = new TextEncoder().encode(body);
  return new Response(
    new ReadableStream({
      start(controller) {
        for (let at = 0; at < bytes.length; at += size)
          controller.enqueue(bytes.slice(at, at + size));
        controller.close();
      },
    }),
  );
}

const reply = (response: Response) => vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response));
const failure = (promise: Promise<unknown>) =>
  promise.then(
    () => expect.fail("the call should have failed"),
    (error: ApiError) => ({ message: error.message, kind: error.kind }),
  );

afterEach(() => vi.unstubAllGlobals());

test("a streamed request reports its stages and resolves with the result", async () => {
  reply(
    streamed(
      lines(
        { event: "progress", stage: "assessing" },
        { event: "progress", stage: "writing" },
        { event: "result", data: { text: "Größe → 5" } },
      ) + "\n",
    ),
  );
  const stages: string[] = [];
  expect(await run("/x", {}, (stage) => stages.push(stage))).toEqual({ text: "Größe → 5" });
  expect(stages).toEqual(["assessing", "writing"]);
});

test("an error inside the stream keeps its message and kind", async () => {
  reply(streamed(lines({ event: "error", kind: "conflict", message: "Already answered." })));
  expect(await failure(run("/x", {}, () => {}))).toEqual({
    message: "Already answered.",
    kind: "conflict",
  });
});

test("a stream that stops without a result counts as a lost connection", async () => {
  reply(streamed(lines({ event: "progress", stage: "assessing" })));
  expect((await failure(run("/x", {}, () => {}))).message).toBe(OFFLINE);
});

test("no network, a refusal and a dead API each say what happened", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
  expect(await failure(getJson("/x"))).toEqual({ message: OFFLINE, kind: "retry" });
  reply(Response.json({ detail: "This interview has expired." }, { status: 410 }));
  expect(await failure(getJson("/x"))).toEqual({
    message: "This interview has expired.",
    kind: "gone",
  });
  reply(new Response("Internal Server Error", { status: 500 }));
  expect((await failure(getJson("/x"))).message).toBe("The server is not answering. Try again.");
  reply(Response.json({ detail: [{ msg: "too long" }] }, { status: 422 }));
  expect((await failure(sendJson("POST", "/x", {}))).kind).toBe("invalid");
});
