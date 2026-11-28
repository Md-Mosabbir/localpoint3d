export default function Header() {
  return (
    <header className="app-header">
      <div className="brand">
        <span className="brand-mark" aria-hidden />
        <span className="brand-name">LocalPoint3D</span>
      </div>
      <p className="tagline">Scan an object in Bangladesh. Find out what it is.</p>
      <span className="status-text" title="Results were computed with our real pipeline beforehand on a GPU, so the demo has no waiting.">
        Prototype · precomputed results
      </span>
    </header>
  );
}
