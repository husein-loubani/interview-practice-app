"use client";

import { CircleAlert, Info, RotateCcw, TriangleAlert } from "lucide-react";
import { useId } from "react";
import ReactMarkdown from "react-markdown";
import { STAGES, type Task } from "@/lib/tasks";

export function PageHead({ title, children }: { title: string; children?: React.ReactNode }) {
  return (
    <header className="page-head">
      <h1>{title}</h1>
      {children && <p>{children}</p>}
    </header>
  );
}

const ICONS = { info: Info, warning: TriangleAlert, problem: CircleAlert };

export function Note({
  kind = "info",
  children,
}: {
  kind?: keyof typeof ICONS;
  children: React.ReactNode;
}) {
  const Icon = ICONS[kind];
  return (
    <div className={`note ${kind}`} role={kind === "problem" ? "alert" : undefined}>
      <Icon size={18} aria-hidden />
      <div className="stack">{children}</div>
    </div>
  );
}

/** What a running request is doing, or why it failed and how to go on. */
export function TaskStatus({
  task,
  onRetry,
  children,
}: {
  task: Task;
  onRetry?: () => void;
  children?: React.ReactNode;
}) {
  return (
    <div aria-live="polite">
      {task.stage !== undefined && (
        <div className="progress-line">
          <span className="dots" aria-hidden>
            <i />
            <i />
            <i />
          </span>
          {STAGES[task.stage] ?? "Connecting"}
        </div>
      )}
      {task.error && (
        <Note kind="problem">
          <p>{task.error.message}</p>
          <div className="row">
            {onRetry && task.error.kind !== "document" && (
              <button type="button" className="button" onClick={onRetry}>
                <RotateCcw size={16} aria-hidden />
                Try again
              </button>
            )}
            {children}
          </div>
        </Note>
      )}
    </div>
  );
}

export function Score({ value }: { value: number }) {
  const level = value < 2.5 ? "low" : value < 3.5 ? "mid" : "high";
  return (
    <span className={`score ${level}`}>
      {Number.isInteger(value) ? value : value.toFixed(1)}
      <small>/5</small>
    </span>
  );
}

/** Model text. Raw HTML in it is dropped, and links and images are not trusted. */
export function Markdown({ text }: { text: string }) {
  return (
    <ReactMarkdown disallowedElements={["a", "img"]} unwrapDisallowed>
      {text}
    </ReactMarkdown>
  );
}

interface TextProps {
  label: string;
  value: string;
  onChange: (value: string) => void;
  limit: number;
  hint?: string;
  placeholder?: string;
  rows?: number;
}

/** A labeled text field; with `rows` it takes several lines and counts near its limit. */
export function TextField({ label, value, onChange, limit, hint, placeholder, rows }: TextProps) {
  const id = useId();
  const nearLimit = value.length > limit * 0.8;
  const shared = {
    id,
    className: "input",
    value,
    placeholder,
    maxLength: limit,
    "aria-describedby": hint || nearLimit ? `${id}-hint` : undefined,
    onChange: (event: { target: { value: string } }) => onChange(event.target.value),
  };
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      {rows ? <textarea rows={rows} {...shared} /> : <input type="text" {...shared} />}
      {(hint || nearLimit) && (
        <div id={`${id}-hint`} className="small muted numbers">
          {hint} {nearLimit && `${value.length} of ${limit} characters.`}
        </div>
      )}
    </div>
  );
}

export function Select({
  label,
  value,
  options,
  onChange,
  hint,
}: {
  label: string;
  value: string;
  options: Record<string, string>;
  onChange: (value: string) => void;
  hint?: string;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select
        id={id}
        className="input"
        value={value}
        onChange={(event) => onChange(event.target.value)}
      >
        {Object.entries(options).map(([key, text]) => (
          <option key={key} value={key}>
            {text}
          </option>
        ))}
      </select>
      {hint && <div className="small muted">{hint}</div>}
    </div>
  );
}

export function Choices({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: Record<string, string>;
  onChange: (value: string) => void;
}) {
  const name = useId();
  return (
    <fieldset>
      <legend>{label}</legend>
      <div className="choices">
        {Object.entries(options).map(([key, text]) => (
          <label key={key} className="choice">
            <input
              type="radio"
              name={name}
              checked={value === key}
              onChange={() => onChange(key)}
            />
            <span>{text}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export function Check({
  checked,
  onChange,
  children,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  children: React.ReactNode;
}) {
  return (
    <label className="check">
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
      />
      <span>{children}</span>
    </label>
  );
}

export function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function download(name: string, text: string, type = "text/markdown"): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}
