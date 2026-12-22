import { useEffect } from "react";
import { getJson } from "./api";
import { describe } from "./tasks";
import { useStored, writeStored } from "./store";
import type { Options } from "./types";

interface Loaded {
  options?: Options;
  problem?: string;
}

const NOTHING: Loaded = {};
let loading = false;

export async function loadOptions(): Promise<void> {
  if (loading) return;
  loading = true;
  try {
    writeStored<Loaded>(
      "options",
      { options: await getJson<Options>("/options") },
      { keep: false },
    );
  } catch (error) {
    writeStored<Loaded>("options", { problem: describe(error).message }, { keep: false });
  } finally {
    loading = false;
  }
}

/** What the server offers. Asked once per page load, and again after a problem. */
export function useOptions(): Loaded {
  const [loaded] = useStored<Loaded>("options", NOTHING);
  useEffect(() => {
    if (loaded === NOTHING) void loadOptions();
  }, [loaded]);
  return loaded;
}
