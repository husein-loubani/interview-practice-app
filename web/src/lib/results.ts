export type Row = Record<string, string | number | boolean | null>;
export type Results = Record<string, Row[]>;

export const num = (row: Row | undefined, column: string): number => Number(row?.[column] ?? NaN);
export const text = (row: Row | undefined, column: string): string => String(row?.[column] ?? "");

const MODELS: Record<string, string> = {
  "anthropic/claude-sonnet-5.5": "Claude Sonnet 5.5",
  "openai/gpt-6.1-sol": "GPT-6.1 Sol",
  "openai/gpt-6-luna": "GPT-6 Luna",
  "typesafe/jev-1.14": "Jev 1.14",
  "gemma4:latest": "Gemma 4 8B, local",
};
export const modelName = (id: string): string => MODELS[id] ?? id;

export const percent = (share: number): string =>
  Number.isNaN(share) ? "n/a" : `${+(share * 100).toFixed(1)}%`;
export const dollars = (cost: number): string => {
  if (Number.isNaN(cost)) return "n/a";
  if (cost === 0) return "free";
  return `$${cost.toFixed(cost < 0.001 ? 5 : cost < 0.01 ? 4 : cost < 1 ? 3 : 2)}`;
};

/** "A", "A and B", "A, B and C". */
export const list = (names: string[]): string =>
  names.length < 2 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;

export function best(rows: Row[], column: string): Row[] {
  const top = Math.max(...rows.map((row) => num(row, column)));
  return rows.filter((row) => num(row, column) === top);
}
