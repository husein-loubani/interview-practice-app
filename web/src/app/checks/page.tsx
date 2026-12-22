"use client";

import { useState } from "react";
import { DeveloperOnly } from "@/components/Lab";
import { Choices, Note, TextField } from "@/components/ui";
import { sendJson } from "@/lib/api";
import { describe } from "@/lib/tasks";
import type { CheckSheet } from "@/lib/types";
import { useLoaded } from "@/lib/useLoaded";

type Item = CheckSheet["items"][number];

function ScoredItem({ sheet, item, number }: { sheet: CheckSheet; item: Item; number: number }) {
  const [values, setValues] = useState(item.values);
  const [failed, setFailed] = useState("");
  const save = async (field: string, value: string) => {
    setValues((now) => ({ ...now, [field]: value }));
    try {
      await sendJson("PUT", `/developer/checks/${sheet.name}/${item.id}`, {
        values: { [field]: value },
      });
      setFailed("");
    } catch (error) {
      setFailed(`Not saved: ${describe(error).message}`);
    }
  };
  const open = sheet.fields.filter((field) => !field.optional && !values[field.name]).length;
  return (
    <article className="panel stack">
      <p className="muted numbers">
        {number} of {sheet.items.length}
        {open === 0 && ", done"}
      </p>
      <h3>{item.shown.question}</h3>
      {item.shown.answer && <p>{item.shown.answer}</p>}
      {item.shown.key_points && (
        <ul aria-label="Key points a good answer covers">
          {item.shown.key_points.map((point) => (
            <li key={point}>{point}</li>
          ))}
        </ul>
      )}
      {sheet.fields.map((field) =>
        field.options.length > 0 ? (
          <Choices
            key={field.name}
            label={field.label}
            value={values[field.name] ?? ""}
            options={Object.fromEntries(
              field.options.map(([value, text]) => [
                value,
                /^\d+$/.test(value) ? `${value}: ${text}` : text,
              ]),
            )}
            onChange={(value) => void save(field.name, value)}
          />
        ) : (
          <details key={field.name}>
            <summary>Add a note</summary>
            <div onBlur={() => void save(field.name, values[field.name] ?? "")}>
              <TextField
                label={`${field.label} (optional)`}
                rows={2}
                value={values[field.name] ?? ""}
                onChange={(value) => setValues((now) => ({ ...now, [field.name]: value }))}
                limit={1000}
              />
            </div>
          </details>
        ),
      )}
      {failed && (
        <Note kind="problem">
          <p>{failed}</p>
        </Note>
      )}
    </article>
  );
}

function Sheet({ name }: { name: string }) {
  const { data: sheet, problem } = useLoaded<CheckSheet>(`/developer/checks/${name}`);
  if (problem) {
    return (
      <Note kind="problem">
        <p>{problem}</p>
      </Note>
    );
  }
  if (!sheet) return null;
  return (
    <section className="stack-lg">
      <div className="stack">
        <h2>{sheet.title}</h2>
        <p>{sheet.items.length > 0 ? sheet.task : "This sheet has no items yet."}</p>
      </div>
      {sheet.items.map((item, index) => (
        <ScoredItem key={item.id} sheet={sheet} item={item} number={index + 1} />
      ))}
    </section>
  );
}

export default function HandChecks() {
  return (
    <DeveloperOnly
      title="Hand checks"
      intro="Your own judgment counts here, so no model score is shown. Every click is saved."
    >
      <div className="stack-lg" style={{ maxWidth: "50rem" }}>
        <Sheet name="strong-answers" />
        <Sheet name="questions" />
      </div>
    </DeveloperOnly>
  );
}
