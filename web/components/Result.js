"use client";
import { useEffect, useState } from "react";
import { percent, prettyName } from "@/lib/format";

export default function Result({ scan, cards, unsureBelow }) {
  const [barWidth, setBarWidth] = useState(0);
  useEffect(() => {
    setBarWidth(0);
    const id = requestAnimationFrame(() => setBarWidth(percent(scan?.confidence ?? 0))); // animate from 0
    return () => cancelAnimationFrame(id);
  }, [scan]);

  if (!scan) {
    return (
      <section className="panel result-panel">
        <h2><span className="step">3</span> What is it?</h2>
        <div className="result-empty">The answer appears here.</div>
      </section>
    );
  }

  const card = cards[scan.predicted];
  const unsure = scan.confidence < unsureBelow;
  return (
    <section className="panel result-panel">
      <h2><span className="step">3</span> What is it?</h2>
      <div className="result">
        <div className="answer">
          <div className={`sure ${unsure ? "unsure" : ""}`}>
            {unsure ? `Not sure: maybe a ${prettyName(scan.top3[1].cls, cards)}` : "Recognised"}
          </div>
          <div className="answer-name">
            {card.name} <span className="bangla">{card.bangla}</span>
          </div>
          <div className="confidence"><div className="confidence-bar" style={{ width: `${barWidth}%` }} /></div>
          <div className="muted">{percent(scan.confidence)} % confident</div>
        </div>
        <div className="card">
          <h3>About this object</h3>
          <p>{card.what_it_is}</p>
          <p><b>Used for:</b> {card.used_for}</p>
          <p><b>Made of:</b> {card.made_of}</p>
        </div>
        <div className="card">
          <h3>Other possibilities</h3>
          {scan.top3.map((t) => (
            <div className="top3-row" key={t.cls}>
              <span>{prettyName(t.cls, cards)}</span>
              <div className="top3-bar"><div style={{ width: `${percent(t.p)}%` }} /></div>
              <span>{percent(t.p)}%</span>
            </div>
          ))}
        </div>
        <div className={`truth ${scan.correct ? "right" : "wrong"}`}>
          For the demo: this scan is really a {prettyName(scan.true, cards)} {scan.correct ? "✓" : "✗"}
        </div>
      </div>
    </section>
  );
}
