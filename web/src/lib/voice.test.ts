import { expect, test } from "vitest";
import { createTurnDetector, plainText } from "./voice";

/** Feeds loudness samples every 50 ms and returns when the detector spoke up. */
function listen(parts: [level: number, ms: number][]) {
  const detect = createTurnDetector();
  const events: [string, number][] = [];
  let now = 0;
  for (const [level, ms] of parts) {
    for (const end = now + ms; now < end; now += 50) {
      const event = detect(level, now);
      if (event) events.push([event, now]);
    }
  }
  return events;
}

test("talking starts a turn at once, and only a real pause ends it", () => {
  const events = listen([
    [0.005, 1000],
    [0.2, 3000],
    [0.005, 1500], // a pause to think
    [0.2, 2000],
    [0.005, 4000],
  ]);
  expect(events).toEqual([
    ["start", 1200],
    ["end", 10_000],
  ]);
});

test("a click or a cough is not an answer", () => {
  expect(
    listen([
      [0.005, 500],
      [0.5, 100],
      [0.005, 3000],
    ]),
  ).toEqual([]);
});

test("steady room noise becomes the new silence", () => {
  expect(
    listen([
      [0.018, 10_000],
      [0.04, 2000],
    ]).length,
  ).toBe(0);
  expect(
    listen([
      [0.018, 10_000],
      [0.2, 2000],
    ])[0]?.[0],
  ).toBe("start");
});

test("the voice does not read markdown or code aloud", () => {
  expect(plainText("Use **recall** at `k`:\n```python\nx = 1\n```")).toBe(
    "Use recall at k:\n (see the code on the screen) ",
  );
});
