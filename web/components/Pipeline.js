// The bar under the viewer: the "Recognise" button, and the pipeline steps while it runs.
// step = index of the running step (0..3), STEPS.length = finished, -1 = not started.
export const STEPS = [
  "Sampling 8,192 points on the scan's surface",
  "PointLLM's 3D encoder turns them into a fingerprint",
  "Our classifier compares it with 14 local objects",
  "PointLLM writes a description",
];

export default function Pipeline({ hasScan, step, onRecognise }) {
  const working = step >= 0 && step < STEPS.length;
  const finished = step === STEPS.length;

  let left;
  if (working) {
    left = (
      <div className="pipeline-step pipeline-swap" key={step}>
        <span className="spinner" aria-hidden />
        <span className="n">{step + 1}/{STEPS.length}</span>
        <span className="shimmer">{STEPS[step]}</span>
      </div>
    );
  } else if (finished) {
    left = <div className="pipeline-step done pipeline-swap" key="done">✓ Recognised · all {STEPS.length} steps done</div>;
  } else {
    left = <p className="pipeline-title" key="idle">{hasScan ? "Look at it in 3D" : "Pick a scan to start"}</p>;
  }

  return (
    <div className={`panel pipeline ${working ? "working" : ""}`} aria-live="polite">
      {left}
      {working && (
        <div className="step-dots" aria-hidden>
          {STEPS.map((s, i) => <i key={s} className={i < step ? "done" : i === step ? "now" : ""} />)}
        </div>
      )}
      <button className="btn-brand" disabled={!hasScan || working} onClick={onRecognise}>
        {finished ? "Recognise again" : "Recognise this object"}&nbsp;&nbsp;<span className="arrow">↗</span>
      </button>
    </div>
  );
}
