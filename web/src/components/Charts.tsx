"use client";

import { useState } from "react";

export interface Bar {
  label: string;
  value: number;
  low?: number;
  high?: number;
  /** The option the app uses. The others step back in gray. */
  chosen?: boolean;
  detail?: string;
}

/** Horizontal bars from zero, one measure at a time, with an interval where there is one. */
export function Bars({
  title,
  bars,
  max,
  format,
}: {
  title: string;
  bars: Bar[];
  max?: number;
  format: (value: number) => string;
}) {
  const [active, setActive] = useState<number | null>(null);
  const top = max ?? Math.max(...bars.map((bar) => bar.high ?? bar.value));
  const share = (value: number) => `${(100 * value) / (top || 1)}%`;
  const anyChosen = bars.some((bar) => bar.chosen);
  return (
    <figure className="chart">
      <figcaption>{title}</figcaption>
      <ul>
        {bars.map((bar, index) => {
          const interval =
            bar.low !== undefined && bar.high !== undefined
              ? `95% interval ${format(bar.low)} to ${format(bar.high)}`
              : "";
          const note = [interval, bar.detail].filter(Boolean).join(". ");
          return (
            <li
              key={bar.label}
              tabIndex={note ? 0 : undefined}
              onPointerEnter={() => setActive(index)}
              onPointerLeave={() => setActive(null)}
              onFocus={() => setActive(index)}
              onBlur={() => setActive(null)}
            >
              <span className={bar.chosen ? "chart-label chosen" : "chart-label"}>{bar.label}</span>
              <span className="chart-track" aria-hidden>
                <i
                  className={anyChosen && !bar.chosen ? "chart-bar other" : "chart-bar"}
                  style={{ width: share(bar.value) }}
                />
                {bar.low !== undefined && bar.high !== undefined && bar.high > bar.low && (
                  <i
                    className="chart-interval"
                    style={{ left: share(bar.low), width: share(bar.high - bar.low) }}
                  />
                )}
              </span>
              <span className="chart-value">{format(bar.value)}</span>
              {note && (
                <span className={active === index ? "chart-note" : "visually-hidden"}>{note}</span>
              )}
            </li>
          );
        })}
      </ul>
    </figure>
  );
}

export interface Column<R> {
  name: string;
  value: (row: R) => string;
  figure?: boolean;
}

export function DataTable<R>({
  caption,
  rows,
  columns,
}: {
  caption: string;
  rows: R[];
  columns: Column<R>[];
}) {
  return (
    <div className="table-scroll" tabIndex={0} role="region" aria-label={caption}>
      <table>
        <caption>{caption}</caption>
        <thead>
          <tr>
            {columns.map(({ name, figure }) => (
              <th key={name} scope="col" className={figure ? "figure" : undefined}>
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {columns.map(({ name, value, figure }) => (
                <td key={name} className={figure ? "figure" : undefined}>
                  {value(row)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
