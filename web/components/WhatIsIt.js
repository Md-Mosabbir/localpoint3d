"use client";
import { useEffect, useState } from "react";
import { percent, prettyName } from "@/lib/format";
import Icon from "./Icon";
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

  if (!scan) {
    return (
      <div className="empty-note">
        <strong>No result yet</strong>
        <span>Pick a scan, then press Recognise this object</span>
      </div>
    );
  }

  const card = cards[scan.predicted];
  const unsure = scan.confidence < unsureBelow;
  return (
    <div className="what stagger">
      <div className="prediction reveal">
        <p className={`status ${unsure ? "unsure" : ""}`}>
          {unsure ? `Not sure, maybe a ${prettyName(scan.top3[1].cls, cards).toLowerCase()}` : "Recognised"}
        </p>
        <div className="answer-name">
          <strong>{prettyName(scan.predicted, cards)}</strong>
          <span className="bangla">{card.bangla}</span>
        </div>
        <p className="confident"><b className="mono">{shownPercent}%</b> confident</p>
        <div className="confidence-track">
          <div className="confidence-fill" style={{ transform: `scaleX(${grown ? scan.confidence : 0})` }} />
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
            <div className="track"><div className="fill" style={{ transform: `scaleX(${grown ? t.p : 0})` }} /></div>
            <span className="pct mono">{percent(t.p)}%</span>
          </div>
        ))}
      </div>
      <p className={`truth ${scan.correct ? "" : "wrong"}`}>
        <Icon name={scan.correct ? "check" : "x"} /> Demo ground truth: this is a {prettyName(scan.true, cards).toLowerCase()}
      </p>
    </div>
  );
}
