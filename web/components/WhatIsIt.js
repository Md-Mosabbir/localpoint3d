"use client";
import { useEffect, useState } from "react";
import { percent, prettyName } from "@/lib/format";
import { useCountUp } from "@/lib/useCountUp";

// "What is it?" tab: our classifier's answer, the fact card, the top 3 and the true label.
export default function WhatIsIt({ scan, cards, unsureBelow }) {
  const [grown, setGrown] = useState(false);   // bars start at 0 and grow to their width one frame later
  useEffect(() => {
    setGrown(false);
    const id = requestAnimationFrame(() => setGrown(true));
    return () => cancelAnimationFrame(id);
  }, [scan]);
  const shownPercent = useCountUp(scan ? percent(scan.confidence) : 0);

  if (!scan) return <p className="empty-note">Pick a scan and press <b>Recognise this object</b>. The answer appears here.</p>;

  const card = cards[scan.predicted];
  const unsure = scan.confidence < unsureBelow;
  return (
    <div className="what stagger">
      <div className="prediction reveal">
        <p className={`status ${unsure ? "unsure" : ""}`}>
          {unsure ? `Not sure · maybe a ${prettyName(scan.top3[1].cls, cards)}` : "Recognised"}
        </p>
        <div className="answer-name">
          <strong>{card.name}</strong>
          <span className="bangla">{card.bangla}</span>
        </div>
        <p className="confident">{shownPercent}% confident</p>
        <div className="confidence-track">
          <div className="confidence-fill" style={{ width: grown ? `${percent(scan.confidence)}%` : 0 }} />
        </div>
      </div>
      <h3>About this object</h3>
      <p className="about">{card.what_it_is}</p>
      <p className="fact-label">Used for</p>
      <p className="fact">{card.used_for}</p>
      <p className="fact-label">Made of</p>
      <p className="fact">{card.made_of}</p>
      <div className="separator" />
      <h3>Other possibilities</h3>
      <div>
        {scan.top3.map((t) => (
          <div className="top3-row" key={t.cls}>
            <span>{prettyName(t.cls, cards)}</span>
            <div className="track"><div className="fill" style={{ width: grown ? `${percent(t.p)}%` : 0 }} /></div>
            <span className="pct">{percent(t.p)}%</span>
          </div>
        ))}
      </div>
      <p className={`truth ${scan.correct ? "" : "wrong"}`}>
        {scan.correct ? "✓" : "✗"}  Demo ground truth: this is a {prettyName(scan.true, cards).toLowerCase()}
      </p>
    </div>
  );
}
