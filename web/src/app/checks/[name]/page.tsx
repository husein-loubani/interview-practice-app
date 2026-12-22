"use client";

import Link from "next/link";
import { use, useState } from "react";
import { DeveloperOnly } from "@/components/Lab";
import { Choices, Note, TextField } from "@/components/ui";
import { sendJson } from "@/lib/api";
import { describe } from "@/lib/tasks";
import type { CheckSheet } from "@/lib/types";
import { useLoaded } from "@/lib/useLoaded";

type Item = CheckSheet["items"][number];

const complete = (sheet: CheckSheet, item: Item) =>
  sheet.fields.every((field) => field.optional || item.values[field.name]);

function Scoring({ name }: { name: string }) {
  const { data: sheet, problem, setData } = useLoaded<CheckSheet>(`/developer/checks/${name}`);
  const [chosen, setChosen] = useState<number | null>(null);
  const [failed, setFailed] = useState("");
  if (problem) {
    return (
      <Note kind="problem">
        <p>{problem}</p>
      </Note>
    );
  }
  if (!sheet) return null;
  if (sheet.items.length === 0) return <p>This sheet has no items yet.</p>;

  const done = sheet.items.filter((item) => complete(sheet, item)).length;
  const firstOpen = sheet.items.findIndex((item) => !complete(sheet, item));
  const index = chosen ?? Math.max(firstOpen, 0);
  const item = sheet.items[index]!;

  const change = (field: string, value: string) =>
    setData({
      ...sheet,
      items: sheet.items.map((other) =>
        other.id === item.id ? { ...other, values: { ...other.values, [field]: value } } : other,
      ),
    });
  const save = async (field: string, value: string) => {
    // Stay on this item: filling the last field must not jump to the next one by itself.
    setChosen(index);
    change(field, value);
    try {
      await sendJson("PUT", `/developer/checks/${name}/${item.id}`, { values: { [field]: value } });
      setFailed("");
    } catch (error) {
      setFailed(`Not saved: ${describe(error).message}`);
    }
  };

  return (
    <div className="stack-lg" style={{ maxWidth: "50rem" }}>
      <p>{sheet.task}</p>
      <div className="row">
        <span className="numbers">
          Item {index + 1} of {sheet.items.length}
        </span>
        <span className="muted numbers">{done} done</span>
      </div>
      <article className="panel stack">
        <h2>{item.shown.question}</h2>
        {item.shown.answer && <p>{item.shown.answer}</p>}
        {item.shown.key_points && (
          <>
            <h3>Key points a good answer covers</h3>
            <ul>
              {item.shown.key_points.map((point) => (
                <li key={point}>{point}</li>
              ))}
            </ul>
          </>
        )}
      </article>
      {sheet.fields.map((field) =>
        field.options.length > 0 ? (
          <Choices
            key={`${item.id}:${field.name}`}
            label={field.label}
            value={item.values[field.name] ?? ""}
            options={Object.fromEntries(
              field.options.map(([value, text]) => [
                value,
                /^\d+$/.test(value) ? `${value}: ${text}` : text,
              ]),
            )}
            onChange={(value) => void save(field.name, value)}
          />
        ) : (
          <div
            key={`${item.id}:${field.name}`}
            onBlur={() => void save(field.name, item.values[field.name] ?? "")}
          >
            <TextField
              label={`${field.label} (optional)`}
              rows={2}
              value={item.values[field.name] ?? ""}
              onChange={(value) => {
                setChosen(index);
                change(field.name, value);
              }}
              limit={1000}
            />
          </div>
        ),
      )}
      {failed && (
        <Note kind="problem">
          <p>{failed}</p>
        </Note>
      )}
      <div className="row">
        <button
          type="button"
          className="button"
          disabled={index === 0}
          onClick={() => setChosen(index - 1)}
        >
          Back
        </button>
        <button
          type="button"
          className="button primary"
          disabled={index === sheet.items.length - 1}
          onClick={() => setChosen(index + 1)}
        >
          Next
        </button>
        <Link className="button quiet" href="/checks">
          All checks
        </Link>
      </div>
      {done === sheet.items.length && (
        <Note>
          <p>Every item has a score. You can still change one.</p>
        </Note>
      )}
    </div>
  );
}

export default function Check({ params }: { params: Promise<{ name: string }> }) {
  const { name } = use(params);
  return (
    <DeveloperOnly
      title={name === "questions" ? "Generated questions" : "Strong answers"}
      intro="Your own judgment counts here, so no model score is shown."
    >
      <Scoring name={name} />
    </DeveloperOnly>
  );
}
