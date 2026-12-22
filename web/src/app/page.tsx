"use client";

import { InterviewRoom } from "@/components/InterviewRoom";
import { SetupPage } from "@/components/Setup";
import { Note, PageHead } from "@/components/ui";
import { INTERVIEW, NOTICE } from "@/lib/interview";
import { useOptions } from "@/lib/options";
import { useStored } from "@/lib/store";
import type { Interview } from "@/lib/types";

export default function MockInterview() {
  const [interview] = useStored<Interview | null>(INTERVIEW, null);
  const [notice] = useStored<string | null>(NOTICE, null);
  const { options } = useOptions();
  if (interview?.transcript.length) {
    return <InterviewRoom interview={interview} limit={options?.limits.answer} />;
  }
  return (
    <>
      <PageHead title="Mock interview">
        Answer one question at a time. After each answer you see what was right, what was missing
        and what was wrong, with a source for every correction.
      </PageHead>
      {notice && (
        <Note kind="warning">
          <p>{notice}</p>
        </Note>
      )}
      <SetupPage interview={interview} />
    </>
  );
}
