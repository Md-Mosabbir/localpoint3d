"use client";
import Thumbnail from "./Thumbnail";
import { scanLabel } from "@/lib/format";

const FILTERS = [
  { key: "all", label: "All" },
  { key: "far", label: "Outdoors & vehicles" },
  { key: "near", label: "Household" },
];

export default function Library({ scans, filter, onFilter, selected, onSelect }) {
  const visible = scans.map((scan, i) => ({ scan, i })).filter(({ scan }) => filter === "all" || scan.group === filter);
  return (
    <section className="panel library" aria-label="Scan library">
      <div className="library-head">
        <h2>Scan library</h2>
        <span className="count">{scans.length} scans</span>
      </div>
      <p className="library-hint">Click a scan or drag it into the viewer.</p>
      <div className="filters" role="group" aria-label="Filter scans">
        {FILTERS.map((f) => (
          <button key={f.key} className={`filter ${filter === f.key ? "active" : ""}`} aria-pressed={filter === f.key} onClick={() => onFilter(f.key)}>
            {f.label}
          </button>
        ))}
      </div>
      {/* key={filter}: the grid re-mounts on a new filter, so the cards animate in again */}
      <div className="gallery" key={filter}>
        {visible.map(({ scan, i }, n) => (
          <button
            key={scan.id}
            className={`scan-card ${selected === i ? "selected" : ""}`}
            style={{ animationDelay: `${Math.min(n, 12) * 25}ms` }}
            draggable
            aria-label={scanLabel(i)}
            onClick={() => onSelect(i)}
            onDragStart={(e) => e.dataTransfer.setData("text/plain", String(i))}
          >
            <Thumbnail points={scan.points} />
            <span>{scanLabel(i)}</span>
            {selected === i && <i className="dot" aria-hidden />}
          </button>
        ))}
      </div>
      <p className="library-foot">Showing {visible.length} of {scans.length} scans</p>
    </section>
  );
}
