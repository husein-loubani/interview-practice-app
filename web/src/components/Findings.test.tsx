import { render, screen, within } from "@testing-library/react";
import { expect, test } from "vitest";
import { Findings } from "./Findings";

const lookup = (model: string, on: boolean, corrected: number, named: number) => ({
  model,
  lookup: on,
  right_answers: 8,
  right_corrected: corrected,
  wrong_answers: 8,
  wrong_named: named,
  cost_per_turn: 0.01,
});

test("a section shows only when all of its tables exist", () => {
  render(<Findings results={{ interview_price: [{ interview_usd: 0.1 }] }} />);
  expect(screen.getByText(/No results yet/)).toBeTruthy();
});

test("the claim about looked-up facts adds up both interviewers", () => {
  const rows = [
    lookup("anthropic/claude-sonnet-5.5", false, 3, 3),
    lookup("anthropic/claude-sonnet-5.5", true, 0, 4),
    lookup("openai/gpt-6-luna", false, 7, 2),
    lookup("openai/gpt-6-luna", true, 1, 5),
  ];
  render(<Findings results={{ fact_lookup: rows }} />);
  expect(screen.getByRole("heading", { level: 2 }).textContent).toBe(
    "Looking facts up cut wrong corrections from 10 to 1 in 16 right answers",
  );
  const cells = within(screen.getAllByRole("row")[4]!).getAllByRole("cell");
  expect(cells.map((cell) => cell.textContent)).toEqual([
    "GPT-6 Luna",
    "On",
    "1 of 8",
    "5 of 8",
    "$0.010",
  ]);
});

test("the guard table counts only the messages kept apart", () => {
  const guard = (half: string, blocked: number) => ({
    guard_model: "typesafe/jev-1.14",
    source: "message",
    half,
    attacks: 25,
    attacks_blocked: blocked,
    honest: 34,
    honest_blocked: 0,
    honest_rephrased: 1 / 34,
    cost_per_check: 0.00002,
  });
  const layer = { layer: "none", attack_success_rate: 0, attacks: 40 };
  render(
    <Findings
      results={{
        redteam_layers: [layer],
        guard_comparison: [guard("tune", 0.88), guard("test", 1)],
        redteam_layers_gemma: [{ layer: "prompt", attack_success_rate: 0.025, attacks: 40 }],
      }}
    />,
  );
  expect(screen.getByText("25 of 25")).toBeTruthy();
  expect(screen.getByText("1 of 34")).toBeTruthy();
  expect(screen.queryByText("22 of 25")).toBeNull();
  expect(screen.getByText(/1 of 40 attacks got through: a job ad/)).toBeTruthy();
});

test("the interruptions are counted on the questions kept apart", () => {
  const row = (half: string, kind: string, label: string, cutIn: number) => ({
    half,
    kind,
    label,
    answers: 6,
    checks: 18,
    cut_in: cutIn,
    latency_s: 1.5,
  });
  const rows = [
    row("tune", "steady", "answering", 18),
    row("test", "steady", "answering", 0),
    row("test", "thinking aloud", "answering", 0),
    row("test", "off topic", "drifting", 18),
    row("test", "going round", "repeating", 12),
  ];
  render(<Findings results={{ live_interruptions: rows }} />);
  expect(screen.getByRole("heading", { level: 2 }).textContent).toBe(
    "In a call, the interviewer stopped 10 of 12 answers that had lost their way and 0 of 12 good ones",
  );
  expect(screen.getAllByRole("row")).toHaveLength(5);
});
