import { percent, prettyName } from "@/lib/format";

// "Why this app exists?": PointLLM alone vs PointLLM with our recognition, for the current scan.
export default function Compare({ scan, cards }) {
  return (
    <section className="compare-panel" aria-label="Why this app exists">
      <h2>Why this app exists</h2>
      <div className="compare">
        <div className="compare-col before">
          <p className="compare-kicker">PointLLM on its own</p>
          {scan ? <p className="compare-quote reveal" key={scan.id}>“{scan.answers.before}”</p>
                : <p className="compare-empty">PointLLM on its own recognised 0 of 22 Bangladeshi objects. Recognise a scan to see its answer.</p>}
        </div>
        <div className="compare-col after">
          <p className="compare-kicker">With LocalPoint3D</p>
          {scan ? (
            <div className="reveal" key={scan.id} style={{ animationDelay: "120ms" }}>
              <p className="compare-name">{prettyName(scan.predicted, cards)}<span className="mono">{percent(scan.confidence)}%</span></p>
              <p className="compare-quote">“{scan.answers.describe}”</p>
            </div>
          ) : (
            <p className="compare-empty">Trained only on 3D models made from web photos, it named 27 of 30 real scans it had never seen.</p>
          )}
        </div>
      </div>
    </section>
  );
}
