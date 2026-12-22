import type { Row } from "@/lib/results";

export interface Finding {
  id: string;
  /** Short name for the list at the top. */
  topic: string;
  tables: string[];
  /** The result as a sentence, worked out from the tables. */
  claim: (tables: Row[][]) => string;
  body: (tables: Row[][]) => React.ReactNode;
}
