"use client";

import Link from "next/link";
import { DeveloperOnly } from "@/components/Lab";
import { Note } from "@/components/ui";
import { useLoaded } from "@/lib/useLoaded";
import type { CheckSheet } from "@/lib/types";

function Sheets() {
  const { data, problem } = useLoaded<Omit<CheckSheet, "items" | "fields">[]>("/developer/checks");
  if (problem) {
    return (
      <Note kind="problem">
        <p>{problem}</p>
      </Note>
    );
  }
  return (
    <ol className="questions">
      {data?.map((sheet) => (
        <li key={sheet.name}>
          <div className="stack">
            <h2>{sheet.title}</h2>
            <p>{sheet.task}</p>
            <div className="row">
              {sheet.total > 0 ? (
                <Link className="button" href={`/checks/${sheet.name}`}>
                  {sheet.done === 0 ? "Start" : sheet.done < sheet.total ? "Continue" : "Review"}
                </Link>
              ) : (
                <span className="muted">This sheet has no items yet.</span>
              )}
              {sheet.total > 0 && (
                <span className="muted numbers">
                  {sheet.done} of {sheet.total} done
                </span>
              )}
            </div>
          </div>
        </li>
      ))}
    </ol>
  );
}

export default function HandChecks() {
  return (
    <DeveloperOnly
      title="Hand checks"
      intro="Two parts of the evaluation need a person's judgment. Every entry is saved as you make it."
    >
      <Sheets />
    </DeveloperOnly>
  );
}
