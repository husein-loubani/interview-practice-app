"use client";

import { Bullets, CoachPage } from "@/components/CoachPage";
import { TextField } from "@/components/ui";

interface Polished {
  polished: string;
  emphasize: string[];
  cut: string[];
  why: string;
}

export default function SelfIntroduction() {
  return (
    <CoachPage<Polished, "target_role" | "pitch">
      name="pitch"
      title="Self-introduction"
      intro="Paste your 30-second introduction. You get a version that leads with evidence, what to emphasize, and what to cut."
      action="Polish my introduction"
      empty="The polished version appears here."
      defaults={(options) => ({ target_role: options.defaults.job_title, pitch: "" })}
      required={["target_role", "pitch"]}
      form={({ values, set, options }) => (
        <>
          <TextField
            label="Target role"
            value={values.target_role}
            onChange={(value) => set("target_role", value)}
            limit={options.limits.short}
          />
          <TextField
            label="Your introduction"
            rows={8}
            value={values.pitch}
            onChange={(value) => set("pitch", value)}
            limit={options.limits.answer}
            placeholder="Hi, I'm a data scientist who..."
          />
        </>
      )}
    >
      {(result) => (
        <>
          <div className="panel stack">
            <h2>Polished</h2>
            <p>{result.polished}</p>
            <p className="muted">{result.why}</p>
          </div>
          {result.emphasize.length > 0 && (
            <div className="stack">
              <h3>
                <span className="pen right">Emphasize</span>
              </h3>
              <Bullets items={result.emphasize} />
            </div>
          )}
          {result.cut.length > 0 && (
            <div className="stack">
              <h3>
                <span className="pen gap">Cut</span>
              </h3>
              <Bullets items={result.cut} />
            </div>
          )}
        </>
      )}
    </CoachPage>
  );
}
