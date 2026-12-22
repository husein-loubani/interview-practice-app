"use client";

import { Bullets, CoachPage } from "@/components/CoachPage";
import { Score, TextField, capitalize } from "@/components/ui";

interface Critique {
  beats: { beat: string; score: number; went_well: string[]; improve: string[] }[];
  overall: number;
  missing: string[];
  rewrite: string;
}

export default function StarAnswers() {
  return (
    <CoachPage<Critique, "question" | "answer">
      name="star"
      title="STAR answers"
      intro="Paste a draft answer to a behavioral question. You get a score for each part (Situation, Task, Action, Result), what to improve, and a tighter version."
      action="Critique my answer"
      empty="Your critique appears here."
      defaults={() => ({
        question: "Tell me about a time you disagreed with a teammate.",
        answer: "",
      })}
      required={["question", "answer"]}
      form={({ values, set, options }) => (
        <>
          <TextField
            label="Question"
            value={values.question}
            onChange={(value) => set("question", value)}
            limit={options.limits.answer}
          />
          <TextField
            label="Your draft answer"
            rows={11}
            value={values.answer}
            onChange={(value) => set("answer", value)}
            limit={options.limits.answer}
            placeholder="When I worked on..., my teammate wanted to..."
          />
        </>
      )}
    >
      {(critique) => (
        <>
          <div className="row">
            <h2>Overall</h2>
            <Score value={critique.overall} />
          </div>
          {critique.beats.map((beat) => (
            <section key={beat.beat} className="stack" aria-label={capitalize(beat.beat)}>
              <div className="row">
                <h3>{capitalize(beat.beat)}</h3>
                <Score value={beat.score} />
              </div>
              <div className="marks">
                <dl>
                  {beat.improve.length > 0 && (
                    <>
                      <dt>
                        <span className="pen gap">Improve</span>
                      </dt>
                      <dd>
                        <Bullets items={beat.improve} />
                      </dd>
                    </>
                  )}
                  {beat.went_well.length > 0 && (
                    <>
                      <dt>
                        <span className="pen right">Good</span>
                      </dt>
                      <dd>
                        <Bullets items={beat.went_well} />
                      </dd>
                    </>
                  )}
                </dl>
              </div>
            </section>
          ))}
          {critique.missing.length > 0 && (
            <div className="stack">
              <h3>An interviewer would still ask about</h3>
              <Bullets items={critique.missing} />
            </div>
          )}
          <div className="panel stack">
            <h3>Tighter version</h3>
            <p>{critique.rewrite}</p>
          </div>
        </>
      )}
    </CoachPage>
  );
}
