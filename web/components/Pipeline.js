import Icon from "./Icon";

// The bar under the viewer: the "Recognise" button, and the pipeline steps while it runs.
// The step text sits in one element that stays mounted (key="working"), so the spinner keeps turning between steps.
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
      <div className="pipeline-step" key="working">
        <span className="spinner" aria-hidden />
        <span className="n mono">{step + 1}/{STEPS.length}</span>
        <span className="shimmer">{STEPS[step]}</span>
      </div>
    );
  } else if (finished) {
    left = <div className="pipeline-step done pipeline-swap" key="done"><Icon name="check" /> Recognised in {STEPS.length} steps</div>;
  } else {
    left = <p className="pipeline-title" key="idle">{hasScan ? "Look at it in 3D" : "Pick a scan to start"}</p>;
  }

  return (
    <div className={`glow pipeline-wrap ${working ? "working" : ""}`}>
    <div className="panel pipeline" aria-live="polite">
      {left}
      <button className="btn-primary" disabled={!hasScan || working} onClick={onRecognise}>
        {finished ? "Recognise again" : "Recognise this object"} <Icon name="arrowUpRight" />
      </button>
    </div>
    </div>
  );
}
