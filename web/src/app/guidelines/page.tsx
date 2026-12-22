"use client";

import { Bullets, CoachPage } from "@/components/CoachPage";
import { Choices, Select } from "@/components/ui";

interface Rubric {
  criteria: {
    name: string;
    what_good_looks_like: string;
    anchors: { level: number; description: string }[];
  }[];
  red_flags: string[];
}

export default function Guidelines() {
  return (
    <CoachPage<Rubric, "round_type" | "track">
      name="guidelines"
      title="How you are scored"
      intro="See what an interviewer looks for in a technical or behavioral round, and what a 1, a 3 and a 5 look like."
      action="Write the guidelines"
      empty="The scoring guidelines appear here."
      defaults={(options) => ({ round_type: "technical", track: options.defaults.track })}
      required={[]}
      form={({ values, set, options }) => (
        <>
          <Choices
            label="Round"
            value={values.round_type}
            options={{ technical: "Technical", behavioral: "Behavioral" }}
            onChange={(value) => set("round_type", value)}
          />
          <Select
            label="Focus"
            value={values.track}
            options={options.tracks}
            onChange={(value) => set("track", value)}
          />
        </>
      )}
    >
      {(rubric) => (
        <>
          {rubric.criteria.map((criterion) => (
            <section key={criterion.name} className="stack" aria-label={criterion.name}>
              <h2>{criterion.name}</h2>
              <p>{criterion.what_good_looks_like}</p>
              <table>
                <thead>
                  <tr>
                    <th scope="col">Score</th>
                    <th scope="col">What it looks like</th>
                  </tr>
                </thead>
                <tbody>
                  {criterion.anchors
                    .toSorted((a, b) => a.level - b.level)
                    .map((anchor) => (
                      <tr key={anchor.level}>
                        <td>{anchor.level}</td>
                        <td>{anchor.description}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </section>
          ))}
          <div className="stack">
            <h2>
              <span className="pen wrong">Red flags</span>
            </h2>
            <Bullets items={rubric.red_flags} />
          </div>
        </>
      )}
    </CoachPage>
  );
}
