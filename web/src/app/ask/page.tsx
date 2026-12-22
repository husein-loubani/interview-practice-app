"use client";

import { Download } from "lucide-react";
import { CoachPage } from "@/components/CoachPage";
import { TextField, download } from "@/components/ui";

interface Suggested {
  questions: { question: string; why: string }[];
}

export default function QuestionsToAsk() {
  return (
    <CoachPage<Suggested, "company" | "role" | "job_ad">
      name="questions"
      title="Questions to ask"
      intro="Name the company and the role. You get questions for the end of the interview, each with what the answer tells you."
      action="Suggest questions"
      empty="The questions appear here."
      defaults={(options) => ({ company: "", role: options.defaults.job_title, job_ad: "" })}
      required={["company", "role"]}
      form={({ values, set, options }) => (
        <>
          <TextField
            label="Company"
            value={values.company}
            onChange={(value) => set("company", value)}
            limit={options.limits.short}
          />
          <TextField
            label="Role"
            value={values.role}
            onChange={(value) => set("role", value)}
            limit={options.limits.short}
          />
          <TextField
            label="Job description (optional)"
            rows={7}
            value={values.job_ad}
            onChange={(value) => set("job_ad", value)}
            limit={options.limits.job_ad}
            hint="The questions then refer to what it says about the team."
          />
        </>
      )}
    >
      {({ questions }) => (
        <>
          <ol className="questions">
            {questions.map(({ question, why }) => (
              <li key={question}>
                <div>
                  <strong>{question}</strong>
                  <p className="muted">{why}</p>
                </div>
              </li>
            ))}
          </ol>
          <p className="small muted">
            The app knows only what you typed here, so check each question against what you learn
            about the company before the interview.
          </p>
          <div>
            <button
              type="button"
              className="button"
              onClick={() =>
                download(
                  "questions_to_ask.txt",
                  questions
                    .map(({ question, why }, index) => `${index + 1}. ${question}\n   ${why}`)
                    .join("\n"),
                  "text/plain",
                )
              }
            >
              <Download size={16} aria-hidden />
              Download the questions
            </button>
          </div>
        </>
      )}
    </CoachPage>
  );
}
