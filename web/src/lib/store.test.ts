import { act, renderHook } from "@testing-library/react";
import { beforeEach, expect, test, vi } from "vitest";
import { appendDraft, forgetLoaded, readStored, useStored, writeStored } from "./store";

beforeEach(() => {
  sessionStorage.clear();
  forgetLoaded();
});

test("a draft survives leaving the page and reloading it", () => {
  const first = renderHook(() => useStored("draft", ""));
  act(() => first.result.current[1]("Recall at k is"));
  first.unmount();
  expect(renderHook(() => useStored("draft", "")).result.current[0]).toBe("Recall at k is");
  forgetLoaded();
  expect(readStored("draft", "")).toBe("Recall at k is");
});

test("a value that is not kept is gone after a reload", () => {
  writeStored("call", true, { keep: false });
  expect(readStored("call", false)).toBe(true);
  forgetLoaded();
  expect(readStored("call", false)).toBe(false);
});

test("a full or damaged storage does not stop the page", () => {
  const full = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
    throw new DOMException("QuotaExceededError");
  });
  writeStored("draft", "kept in memory");
  full.mockRestore();
  expect(readStored("draft", "")).toBe("kept in memory");
  sessionStorage.setItem("interview-practice:broken", "{not json");
  expect(readStored("broken", "fallback")).toBe("fallback");
});

test("dictated text is added after what is already there", () => {
  appendDraft("draft", "First part.");
  appendDraft("draft", "");
  appendDraft("draft", "Second part.");
  expect(readStored("draft", "")).toBe("First part. Second part.");
});
