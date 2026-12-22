"use client";

import { Download } from "lucide-react";
import Link from "next/link";
import { Bullets, CoachPage } from "@/components/CoachPage";
import { TextField, download } from "@/components/ui";

interface Plan {
  role_summary: string;
  key_skills: string[];
  interview_topics: string[];
  rounds: { name: string; likely_questions: string[] }[];
  study_plan: { title: string; detail: string }[];
}

export default function JobDescription() {
  return (
    <CoachPage<Plan, "job_ad" | "cv">
      name="plan"
      title="Job description"
      intro="Paste a job description to get the key skills, the likely interview topics and a study plan."
      action="Analyze the job"
      empty="The skills, topics and study plan appear here."
      defaults={() => ({ job_ad: "", cv: "" })}
      required={["job_ad"]}
      form={({ values, set, options }) => (
        <>
          <TextField
            label="Job description"
            rows={13}
            value={values.job_ad}
            onChange={(value) => set("job_ad", value)}
            limit={options.limits.job_ad}
            placeholder="Job title, about the role, responsibilities, requirements..."
          />
          <TextField
            label="Your background (optional)"
            rows={5}
            value={values.cv}
            onChange={(value) => set("cv", value)}
            limit={options.limits.cv}
            hint="Skills your background does not show yet move to the top of the study plan."
          />
        </>
      )}
    >
      {(plan) => (
        <>
          <p>{plan.role_summary}</p>
          <div className="stack">
            <h2>Key skills</h2>
            <ul className="tags">
              {plan.key_skills.map((skill) => (
                <li key={skill}>{skill}</li>
              ))}
            </ul>
          </div>
          <div className="stack">
            <h2>Likely topics</h2>
            <Bullets items={plan.interview_topics} />
          </div>
          <div className="stack">
            <h2>Study plan</h2>
            <ol className="questions">
              {plan.study_plan.map((step) => (
                <li key={step.title}>
                  <div>
                    <strong>{step.title}</strong>
                    <p>{step.detail}</p>
                  </div>
                </li>
              ))}
            </ol>
          </div>
          <details>
            <summary>Likely questions by interview round</summary>
            <div className="stack">
              {plan.rounds.map((round) => (
                <div key={round.name} className="stack">
                  <h3>{round.name}</h3>
                  <Bullets items={round.likely_questions} />
                </div>
              ))}
            </div>
          </details>
          <div className="row">
            <button
              type="button"
              className="button"
              onClick={() =>
                download("job_analysis.json", JSON.stringify(plan, null, 2), "application/json")
              }
            >
              <Download size={16} aria-hidden />
              Download as JSON
            </button>
            <Link className="button quiet" href="/ask">
              Next: questions to ask them
            </Link>
          </div>
        </>
      )}
    </CoachPage>
  );
}
