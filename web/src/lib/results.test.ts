import { expect, test } from "vitest";
import { best, dollars, list, num, percent } from "./results";

test("numbers read well at every size", () => {
  expect([1, 0.9467, 0, NaN].map(percent)).toEqual(["100%", "94.7%", "0%", "n/a"]);
  expect([0, 0.00023, 0.0094, 0.0913, 1.5, NaN].map(dollars)).toEqual([
    "free",
    "$0.00023",
    "$0.0094",
    "$0.091",
    "$1.50",
    "n/a",
  ]);
  expect(num(undefined, "x")).toBeNaN();
});

test("names join as a sentence", () => {
  expect([[], ["A"], ["A", "B"], ["A", "B", "C"]].map(list)).toEqual([
    "",
    "A",
    "A and B",
    "A, B and C",
  ]);
});

test("a tie returns every winner", () => {
  const rows = [{ rate: 1 }, { rate: 0.9 }, { rate: 1 }];
  expect(best(rows, "rate")).toEqual([rows[0], rows[2]]);
});
