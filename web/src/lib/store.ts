import { useCallback, useSyncExternalStore } from "react";

/**
 * Values that outlive a page: drafts, results and the running interview.
 *
 * Everything lives outside the components, so opening another page loses nothing, and a copy
 * goes to sessionStorage, so a reload loses nothing either. The browser clears it when the
 * tab is closed.
 */
const PREFIX = "interview-practice:";
const values = new Map<string, unknown>();
const listeners = new Map<string, Set<() => void>>();

export function readStored<T>(key: string, fallback: T): T {
  if (!values.has(key)) {
    let saved: string | null = null;
    try {
      saved = sessionStorage.getItem(PREFIX + key);
    } catch {
      // Storage can be switched off; the value then lives as long as the page.
    }
    if (saved === null) return fallback;
    try {
      values.set(key, JSON.parse(saved));
    } catch {
      return fallback;
    }
  }
  return values.get(key) as T;
}

export function writeStored<T>(key: string, value: T, { keep = true } = {}): void {
  values.set(key, value);
  try {
    if (keep && value !== undefined && value !== null) {
      sessionStorage.setItem(PREFIX + key, JSON.stringify(value));
    } else {
      sessionStorage.removeItem(PREFIX + key);
    }
  } catch {
    // A full or disabled storage must not stop the interview.
  }
  listeners.get(key)?.forEach((notify) => notify());
}

function subscribe(key: string, notify: () => void): () => void {
  const group = listeners.get(key) ?? new Set();
  listeners.set(key, group.add(notify));
  return () => group.delete(notify);
}

/** `fallback` must keep its identity between renders: a constant, not a literal. */
export function useStored<T>(key: string, fallback: T): [T, (value: T) => void] {
  const value = useSyncExternalStore(
    useCallback((notify: () => void) => subscribe(key, notify), [key]),
    () => readStored(key, fallback),
    () => fallback,
  );
  return [value, useCallback((next: T) => writeStored(key, next), [key])];
}

/** Adds dictated text to what is already in a draft. */
export function appendDraft(key: string, text: string): void {
  if (text) writeStored(key, [readStored(key, "").trim(), text].filter(Boolean).join(" "));
}

/** Forget what this page load knows, as a reload does. For tests. */
export function forgetLoaded(): void {
  values.clear();
}
