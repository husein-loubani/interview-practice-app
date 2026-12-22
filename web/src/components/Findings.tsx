"use client";

import type { Results } from "@/lib/results";
import { CHOICES } from "./findings/choices";
import { SAFEGUARDS } from "./findings/safeguards";

const FINDINGS = [...CHOICES, ...SAFEGUARDS];

export function Findings({ results }: { results: Results }) {
  // A section appears once all of its tables exist.
  const ready = FINDINGS.filter(({ tables }) => tables.every((name) => results[name]?.length));
  if (ready.length === 0) return <p>No results yet. Run the evaluation first.</p>;
  return (
    <>
      <nav aria-label="Results">
        <ul className="plain-list tags">
          {ready.map(({ id, topic }) => (
            <li key={id}>
              <a href={`#${id}`}>{topic}</a>
            </li>
          ))}
        </ul>
      </nav>
      {ready.map(({ id, topic, tables, claim, body }) => {
        const rows = tables.map((name) => results[name]!);
        return (
          <section key={id} id={id} className="finding stack">
            <h2>{claim(rows)}</h2>
            <span className="visually-hidden">{topic}</span>
            {body(rows)}
          </section>
        );
      })}
    </>
  );
}
