import { percent } from "@/lib/format";

export default function Compare({ scan, cards }) {
  const card = scan ? cards[scan.predicted] : null;
  return (
    <section className="panel compare-panel">
      <h2>Why this app exists</h2>
      <div className="compare">
        <div className="compare-col before">
          <div className="compare-title">PointLLM on its own</div>
          <div className="compare-text muted">{scan ? `“${scan.answers.before}”` : "–"}</div>
        </div>
        <div className="compare-col after">
          <div className="compare-title">With LocalPoint3D</div>
          <div className="compare-text muted">
            {scan ? `${card.name} (${percent(scan.confidence)} %): “${scan.answers.describe}”` : "–"}
          </div>
        </div>
      </div>
      <p className="muted small">
        PointLLM is a 3D AI model trained on Western 3D datasets: out of the box it recognised 0 of 22 Bangladeshi
        objects. LocalPoint3D taught it 14 local object types using only 3D models made from web photos. On 30 real
        scans it had never seen, it named 27 correctly.
      </p>
    </section>
  );
}
