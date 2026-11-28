export default function Header({ busy }) {
  return (
    <header className="app-header">
      <div className="brand">
        <span className={`brand-mark ${busy ? "busy" : ""}`} aria-hidden />
        <span className="brand-name">LocalPoint3D</span>
      </div>
      <p className="tagline">Scan an object in Bangladesh. Find out what it is.</p>
      <span className="pill" title="Results were computed with our real pipeline beforehand on a GPU, so the demo has no waiting.">
        Prototype
      </span>
    </header>
  );
}
