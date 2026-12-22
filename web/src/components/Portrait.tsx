/** The interviewer's face. The files are made by `python -m interview_practice.images`. */
export function Portrait({ persona, size }: { persona: string; size: number }) {
  return (
    // Already small WebP files, so the image optimizer would only add a hop.
    // eslint-disable-next-line @next/next/no-img-element
    <img
      className="portrait"
      src={`/interviewers/${persona}.webp`}
      alt=""
      width={size}
      height={size}
    />
  );
}
