// The four pipeline steps, ticked off while the precomputed result is "computed".
// current = index of the running step; steps before it are done. -1 = not started.
export const STEPS = [
  "Sampling 8,192 points on the scan's surface",
  "PointLLM's 3D encoder turns them into a fingerprint",
  "Our trained classifier compares it with 14 local objects",
  "PointLLM prepares a description",
];

export default function Steps({ current }) {
  if (current < 0) return null;
  return (
    <ol className="steps">
      {STEPS.map((s, i) => (
        <li key={s} className={i < current ? "done" : i === current ? "running" : ""}>{s}</li>
      ))}
    </ol>
  );
}
