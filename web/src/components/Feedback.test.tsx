import { render, screen } from "@testing-library/react";
import { expect, test } from "vitest";
import type { Assessment, FactCheck } from "@/lib/types";
import { Feedback, safeUrl } from "./Feedback";

const assessment: Assessment = {
  strengths: ["Clear definition."],
  gaps: [],
  factual_errors: ["FAISS HNSW is approximate."],
  scores: { correctness: 3, depth: 3, communication: 4, structure: 4 },
  overall: 3,
  summary: "",
};
const check: FactCheck = {
  correction: "FAISS HNSW is approximate.",
  verdict: "supported",
  title: "Faiss indexes",
  url: "https://github.com/facebookresearch/faiss/wiki",
  quote: "IndexHNSWFlat is approximate.",
};
const show = (checks: FactCheck[]) => render(<Feedback assessment={assessment} checks={checks} />);

test("a correction shows the sentence and the page that back it", () => {
  show([check]);
  expect(screen.getByRole("link", { name: /Faiss indexes/ }).getAttribute("href")).toBe(check.url);
  expect(screen.getByText(/IndexHNSWFlat is approximate/)).toBeTruthy();
  expect(screen.queryByText("Missing")).toBeNull();
});

test("a correction without a source says it is not sure", () => {
  show([{ ...check, verdict: "unsure", url: "", quote: "" }]);
  expect(screen.getByText("I am not sure about this one.")).toBeTruthy();
  expect(screen.queryByRole("link")).toBeNull();
});

test("an address that is not a web page never becomes a link", () => {
  expect(safeUrl("javascript:alert(1)")).toBeNull();
  show([{ ...check, url: "javascript:alert(1)" }]);
  expect(screen.queryByRole("link")).toBeNull();
});
