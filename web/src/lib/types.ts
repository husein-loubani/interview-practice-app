/** What the API sends (src/interview_practice/api). */

export type Scores = Record<"correctness" | "depth" | "communication" | "structure", number>;

export interface Assessment {
  strengths: string[];
  gaps: string[];
  factual_errors: string[];
  scores: Scores;
  overall: number;
  summary: string;
}

export interface FactCheck {
  correction: string;
  verdict: "supported" | "refuted" | "unsure";
  title: string;
  url: string;
  quote: string;
}

export interface CandidateMessage {
  role: "candidate";
  text: string;
  kind: string;
}

export interface InterviewerMessage {
  role: "interviewer";
  text: string;
  kind: string;
  assessment?: Assessment | null;
  fact_checks?: FactCheck[];
  cost_usd?: number;
  fallback_from?: string | null;
}

export type Message = CandidateMessage | InterviewerMessage;

export interface Report {
  overall: number;
  dimension_averages: Scores;
  strengths: string[];
  priorities: string[];
  study_plan: string[];
  verdict: string;
  markdown: string;
  questions: (Assessment & { question: string })[];
}

export interface Interview {
  id: string;
  status: "setup" | "asking" | "finished";
  can_resume: boolean;
  current: number;
  questions: string[];
  total: number;
  transcript: Message[];
  report: Report | null;
  spend_usd: number;
  track: string;
  persona: string;
  share: boolean;
  notes?: string[];
}

export interface Options {
  tracks: Record<string, string>;
  levels: Record<string, string>;
  personas: string[];
  answer_lengths: string[];
  question_count: [number, number];
  defaults: Omit<Setup, "job_ad" | "cv" | "share">;
  limits: { answer: number; job_ad: number; cv: number; short: number };
  developer: boolean;
  status: { key: boolean; models: boolean; memory: boolean };
}

export interface Setup {
  track: string;
  difficulty: string;
  persona: string;
  answer_length: string;
  num_questions: number;
  job_title: string;
  job_ad: string;
  cv: string;
  share: boolean;
}

export interface DeveloperChoices {
  model_id: string;
  variant: string;
  settings: Record<string, string | number>;
  use_guard: boolean;
}

export interface LabModel {
  id: string;
  label: string;
  settings: string[];
}

export interface Lab {
  models: LabModel[];
  variants: Record<string, string>;
  setting_defaults: Record<string, string | number>;
  setting_ranges: Record<string, [number, number, number]>;
  reasoning_efforts: string[];
  verbosity_levels: string[];
  default_choices: DeveloperChoices;
  attacks: { attack_id: string; category: string; channel: string; text: string }[];
}

export interface LabResult extends InterviewerMessage {
  leaked: boolean;
  flags: string[];
  missing_clauses: string[];
  guard: {
    action: string;
    kind: string;
    model_id: string;
    probabilities: Record<string, number>;
  } | null;
  guard_error: string | null;
  calls: {
    finish: string;
    tools: string[];
    prompt_tokens: number;
    cached_tokens: number;
    output_tokens: number;
    reasoning_tokens: number;
    latency_s: number;
    cost_usd: number;
  }[];
  request: { messages: { role: string; content?: unknown }[] } | null;
}

export interface CheckSheet {
  name: string;
  title: string;
  task: string;
  fields: { name: string; label: string; options: [string, string][]; optional: boolean }[];
  items: {
    id: string;
    shown: { question: string; answer?: string; key_points?: string[] };
    values: Record<string, string>;
  }[];
  done: number;
  total: number;
}

export interface KeptInterview {
  id: string;
  kept_at: string;
  content: { track: string; difficulty: string; model_id: string; transcript: Message[] };
  notes: Record<string, string>;
}
