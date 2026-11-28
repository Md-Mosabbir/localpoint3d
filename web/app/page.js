"use client";
// The whole demo is one page. State lives here and is passed down to the panels as props.
import { useRef, useState } from "react";
import Header from "@/components/Header";
import Library from "@/components/Library";
import PointCloudViewer from "@/components/PointCloudViewer";
import Steps, { STEPS } from "@/components/Steps";
import Result from "@/components/Result";
import Chat from "@/components/Chat";
import Compare from "@/components/Compare";
import { useDemoData } from "@/lib/useDemoData";
import { scanLabel, wait } from "@/lib/format";

export default function Home() {
  const { data, error } = useDemoData();
  const [filter, setFilter] = useState("all");
  const [selected, setSelected] = useState(null); // index into data.scans
  const [step, setStep] = useState(-1);           // running pipeline step, -1 = not started
  const [analysed, setAnalysed] = useState(false);
  const run = useRef(0); // bumps on every new scan, so an old animation stops if the user picks another scan

  function selectScan(i) {
    if (!data?.scans[i]) return;
    run.current += 1;
    setSelected(i);
    setStep(-1);
    setAnalysed(false);
  }

  async function recognise() {
    const myRun = run.current;
    setAnalysed(false);
    for (let i = 0; i <= STEPS.length; i++) {
      setStep(i);
      if (i < STEPS.length) await wait(550);
      if (run.current !== myRun) return;
    }
    setAnalysed(true);
  }

  if (error) return <p className="load-message">demo_cache.json not found. Run notebook 08 and copy it to web/public/.</p>;
  if (!data) return <p className="load-message">Loading scans…</p>;

  const scan = selected === null ? null : data.scans[selected];
  const busy = step >= 0 && !analysed;
  const shown = analysed ? scan : null;

  return (
    <>
      <Header />
      <main className="layout">
        <Library scans={data.scans} filter={filter} onFilter={setFilter} selected={selected} onSelect={selectScan} />

        <section className="panel viewer-panel">
          <h2><span className="step">2</span> Look at it in 3D</h2>
          <PointCloudViewer
            points={scan?.points ?? null}
            label={scan ? `${scanLabel(selected)} · ${scan.points.length.toLocaleString()} points shown` : ""}
            onDropScan={selectScan}
          />
          <div className="viewer-actions">
            <span className="hint">Drag to rotate · scroll to zoom</span>
            <button className="primary" disabled={!scan || busy} onClick={recognise}>Recognise this object</button>
          </div>
          <Steps current={step} />
        </section>

        <Result scan={shown} cards={data.cards} unsureBelow={data.unsure_below} />
        <Chat key={`${selected}-${analysed}`} scan={shown} cards={data.cards} questions={data.questions} />
        <Compare scan={shown} cards={data.cards} />
      </main>
    </>
  );
}
