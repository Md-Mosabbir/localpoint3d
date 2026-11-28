export default function Header() {
  return (
    <header className="top">
      <div className="brand">
        <span className="logo">◈</span>
        <div>
          <h1>LocalPoint3D</h1>
          <p>Scan an object in Bangladesh. Find out what it is.</p>
        </div>
      </div>
      <div className="badge" title="Results were computed with our real pipeline beforehand, so the demo has no GPU delays.">
        Prototype · precomputed results
      </div>
    </header>
  );
}
