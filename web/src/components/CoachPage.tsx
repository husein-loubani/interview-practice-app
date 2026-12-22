"use client";

import { useOptions } from "@/lib/options";
import { useStored } from "@/lib/store";
import { runTask, useTask } from "@/lib/tasks";
import type { Options } from "@/lib/types";
import { ServerProblems } from "./Setup";
import { Note, PageHead, TaskStatus } from "./ui";

interface Kept<T, K extends string> {
  result: T;
  inputs: Record<K, string>;
}

interface FormProps<K extends string> {
  values: Record<K, string>;
  set: (name: K, value: string) => void;
  options: Options;
}

/** `T` is the result, `K` the names of the fields. */
interface Props<T, K extends string> {
  /** Also the endpoint: /api/coach/{name}. */
  name: string;
  title: string;
  intro: string;
  action: string;
  empty: string;
  defaults: (options: Options) => Record<K, string>;
  required: K[];
  form: (props: FormProps<K>) => React.ReactNode;
  children: (result: T) => React.ReactNode;
}

/** One request, one result. What was typed and what came back both survive a page change. */
export function CoachPage<T, K extends string>(props: Props<T, K>) {
  const { options } = useOptions();
  return (
    <>
      <PageHead title={props.title}>{props.intro}</PageHead>
      <ServerProblems />
      {options && <CoachForm {...props} options={options} />}
    </>
  );
}

function CoachForm<T, K extends string>({
  name,
  action,
  empty,
  defaults,
  required,
  form,
  children,
  options,
}: Props<T, K> & { options: Options }) {
  const [typed, setTyped] = useStored<Record<K, string> | null>(`${name}:inputs`, null);
  const [kept, setKept] = useStored<Kept<T, K> | null>(`${name}:result`, null);
  const task = useTask(name);
  const values = typed ?? defaults(options);
  const ready = required.every((field) => values[field].trim());
  const stale = kept !== null && JSON.stringify(values) !== JSON.stringify(kept.inputs);

  const run = async () => {
    const result = await runTask<T>(name, `/coach/${name}`, values);
    if (result) setKept({ result, inputs: values });
  };

  return (
    <div className="split">
      <form
        className="stack"
        onSubmit={(event) => {
          event.preventDefault();
          void run();
        }}
      >
        {form({ values, options, set: (field, value) => setTyped({ ...values, [field]: value }) })}
        <div>
          <button
            type="submit"
            className="button primary"
            disabled={!ready || !options.status.key || task.stage !== undefined}
          >
            {action}
          </button>
        </div>
      </form>
      <section className="stack-lg" aria-label="Result">
        <TaskStatus task={task} onRetry={() => void run()} />
        {kept && stale && (
          <Note kind="warning">
            <p>You changed the text after this was written. Run it again to update it.</p>
          </Note>
        )}
        {kept ? children(kept.result) : <p className="muted">{empty}</p>}
      </section>
    </div>
  );
}

export function Bullets({ items }: { items: string[] }) {
  return (
    <ul>
      {items.map((item) => (
        <li key={item}>{item}</li>
      ))}
    </ul>
  );
}
