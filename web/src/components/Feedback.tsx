import { ExternalLink } from "lucide-react";
import type { Assessment, FactCheck } from "@/lib/types";
import { Score, capitalize } from "./ui";

/** Only web addresses become links; anything else a model wrote stays text. */
export function safeUrl(url: string): string | null {
  return /^https?:\/\//i.test(url) ? url : null;
}

function Source({ check }: { check?: FactCheck }) {
  if (!check) return null;
  const url = safeUrl(check.url);
  if (check.verdict !== "supported" || !url) {
    return (
      <div className="source">
        <span>
          <strong>I am not sure about this one.</strong> No official page or paper I found settles
          it, so check it yourself.
        </span>
      </div>
    );
  }
  return (
    <div className="source">
      <span>“{check.quote}”</span>
      <a href={url} target="_blank" rel="noreferrer">
        {check.title || new URL(url).hostname} <ExternalLink size={13} aria-label="(new tab)" />
      </a>
    </div>
  );
}

/** The interviewer's marks on one answer: right, missing and wrong. */
export function Feedback({
  assessment,
  checks = [],
}: {
  assessment: Assessment;
  checks?: FactCheck[];
}) {
  const rows = [
    { pen: "wrong", label: "Wrong", items: assessment.factual_errors },
    { pen: "gap", label: "Missing", items: assessment.gaps },
    { pen: "right", label: "Right", items: assessment.strengths },
  ].filter((row) => row.items.length > 0);
  return (
    <div className="marks panel">
      <div className="row">
        <Score value={assessment.overall} />
        <span className="small muted numbers">
          {Object.entries(assessment.scores)
            .map(([name, score]) => `${capitalize(name)} ${score}`)
            .join(", ")}
        </span>
      </div>
      <dl>
        {rows.map(({ pen, label, items }) => (
          <div key={pen} style={{ display: "contents" }}>
            <dt>
              <span className={`pen ${pen}`}>{label}</span>
            </dt>
            <dd>
              <ul>
                {items.map((item) => (
                  <li key={item}>
                    {item}
                    {pen === "wrong" && (
                      <Source check={checks.find((check) => check.correction === item)} />
                    )}
                  </li>
                ))}
              </ul>
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
