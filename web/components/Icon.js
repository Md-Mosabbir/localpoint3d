// Small line icons drawn like lucide (24px grid, 1.5 stroke), so every icon on the page comes from one set.
// They use currentColor, so they take the colour of the text around them.
const PATHS = {
  reset: ["M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8", "M3 3v5h5"],
  minus: ["M5 12h14"],
  plus: ["M5 12h14", "M12 5v14"],
  arrowUpRight: ["M7 7h10v10", "M7 17 17 7"],
  check: ["M20 6 9 17l-5-5"],
  x: ["M18 6 6 18", "M6 6l12 12"],
};

export default function Icon({ name, size = 16 }) {
  return (
    <svg className="lucide" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {PATHS[name].map((d) => <path key={d} d={d} />)}
    </svg>
  );
}

// The icons from the Figma file, used as a mask so they also take the text colour (see .icon in globals.css).
export function FigmaIcon({ src, size = 18 }) {
  return <span className="icon" style={{ "--src": `url(${src})`, width: size, height: size }} aria-hidden="true" />;
}
