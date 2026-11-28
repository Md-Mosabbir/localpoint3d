"use client";
import { useEffect, useState } from "react";

// Loads public/demo_cache.json once (written by notebooks/08_demo_cache.ipynb on a Kaggle GPU).
// cards are turned into an object keyed by class, so cards["tubewell"] gives that fact card.
export function useDemoData() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    fetch("/demo_cache.json")
      .then((r) => {
        if (!r.ok) throw new Error(r.status);
        return r.json();
      })
      .then((raw) => {
        const cards = Object.fromEntries(raw.cards.map((c) => [c.cls, c]));
        setData({ ...raw, cards });
      })
      .catch(() => setError(true));
  }, []);

  return { data, error };
}
