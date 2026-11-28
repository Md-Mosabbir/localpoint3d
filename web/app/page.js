"use client";
// The whole demo is one page. State lives here and is passed down to the panels as props.
import { useRef, useState } from "react";
import Header from "@/components/Header";
import Library from "@/components/Library";
import PointCloudViewer from "@/components/PointCloudViewer";
import Pipeline, { STEPS } from "@/components/Pipeline";
import Inspector from "@/components/Inspector";
import Compare from "@/components/Compare";
import { useDemoData } from "@/lib/useDemoData";
import { scanLabel, wait } from "@/lib/format";

const STEP_MS = 900; // how long each pipeline step shows (the results are already computed)

export default function Home() {
  const { data, error } = useDemoData();
  const [filter, setFilter] = useState("all");
  const [selected, setSelected] = useState(null); // index into data.scans
  const [step, setStep] = useState(-1);           // running step; STEPS.length = done; -1 = not started
  const [tab, setTab] = useState("what");
  const run = useRef(0); // bumps on every new scan, so an old animation stops if the user picks another scan

  function selectScan(i) {
    if (!data?.scans[i]) return;
    run.current += 1;
    setSelected(i);
    setStep(-1);
  }

  async function recognise() {
    const myRun = ++run.current;
    for (let i = 0; i < STEPS.length; i++) {
      setStep(i);
      await wait(STEP_MS);
      if (run.current !== myRun) return;
    }
    setStep(STEPS.length);
    setTab("what");
  }

  if (error) return <p className="load-message">demo_cache.json not found. Run notebook 08 and copy it to web/public/.</p>;
  if (!data) return <p className="load-message">Loading scans…</p>;

  const scan = selected === null ? null : data.scans[selected];
  const working = step >= 0 && step < STEPS.length;
  const shown = step === STEPS.length ? scan : null; // results appear only after "recognising"

  return (
    <>
      <Header busy={working} />
      <main className="layout">
        <Library scans={data.scans} filter={filter} onFilter={setFilter} selected={selected} onSelect={selectScan} />
        <div className="centre">
          <PointCloudViewer
            points={scan?.points ?? null}
            title={scan ? scanLabel(selected) : ""}
            working={working}
            onDropScan={selectScan}
          />
          <Pipeline hasScan={!!scan} step={step} onRecognise={recognise} />
        </div>
        <Inspector
          tab={tab}
          onTab={setTab}
          scan={shown}
          scanName={scan ? scanLabel(selected) : ""}
          cards={data.cards}
          unsureBelow={data.unsure_below}
          questions={data.questions}
          chatKey={`${selected}-${step === STEPS.length}`}
        />
        <Compare scan={shown} cards={data.cards} />
      </main>
    </>
  );
}
