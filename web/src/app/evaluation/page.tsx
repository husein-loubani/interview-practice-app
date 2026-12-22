"use client";

import { Findings } from "@/components/Findings";
import { Note, PageHead } from "@/components/ui";
import type { Results } from "@/lib/results";
import { useLoaded } from "@/lib/useLoaded";

export default function Evaluation() {
  const { data, problem, reload } = useLoaded<Results>("/results");
  return (
    <>
      <PageHead title="Evaluation">
        Which model, prompt and defenses the app uses, and the measurements behind each choice.
        Every number here is read from the result tables, so a new run updates this page.
      </PageHead>
      {problem && (
        <Note kind="problem">
          <p>{problem}</p>
          <button type="button" className="button" onClick={() => void reload()}>
            Try again
          </button>
        </Note>
      )}
      {data && <Findings results={data} />}
    </>
  );
}
