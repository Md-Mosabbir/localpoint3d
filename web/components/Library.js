"use client";
import Thumbnail from "./Thumbnail";
import { scanLabel } from "@/lib/format";

const FILTERS = [
  { key: "all", label: "All" },
  { key: "far", label: "Outdoors & vehicles" },
  { key: "near", label: "Household" },
];

export default function Library({ scans, filter, onFilter, selected, onSelect }) {
  return (
    <section className="panel library">
      <h2><span className="step">1</span> Choose a scan</h2>
      <p className="hint">Click a scan, or drag it onto the viewer.</p>
      <div className="filters">
        {FILTERS.map((f) => (
          <button key={f.key} className={`chip ${filter === f.key ? "active" : ""}`} onClick={() => onFilter(f.key)}>
            {f.label}
          </button>
        ))}
      </div>
      <div className="gallery">
        {scans.map((scan, i) =>
          filter !== "all" && scan.group !== filter ? null : (
            <button
              key={scan.id}
              className={`thumb ${selected === i ? "selected" : ""}`}
              draggable
              onClick={() => onSelect(i)}
              onDragStart={(e) => e.dataTransfer.setData("text/plain", String(i))}
            >
              <Thumbnail points={scan.points} />
              <span>{scanLabel(i)}</span>
            </button>
          )
        )}
      </div>
    </section>
  );
}
