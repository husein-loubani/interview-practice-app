import { useCallback, useEffect, useState } from "react";
import { getJson } from "./api";
import { describe } from "./tasks";

/** Data for one page, asked from the server each time the page opens. */
export function useLoaded<T>(path: string) {
  const [data, setData] = useState<T | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const load = useCallback(async () => {
    try {
      const next = await getJson<T>(path);
      setData(next);
      setProblem(null);
    } catch (error) {
      setProblem(describe(error).message);
    }
  }, [path]);
  useEffect(() => {
    // The state is set after the request returns, not while the effect runs.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void load();
  }, [load]);
  return { data, problem, reload: load, setData };
}
