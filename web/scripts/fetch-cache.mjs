// Runs before `next build` (the "prebuild" script in package.json).
// Builds from GitHub have no public/demo_cache.json (it is gitignored), so this downloads it from
// Vercel Blob, using the URL in the DEMO_CACHE_URL environment variable (set in the Vercel project).
// When the file already exists (a deploy from the laptop, or local dev) it does nothing.
import { existsSync, writeFileSync } from "node:fs";

const target = "public/demo_cache.json";

if (existsSync(target)) {
  console.log(`${target} already here, not downloading`);
} else {
  const url = process.env.DEMO_CACHE_URL;
  if (!url) throw new Error(`${target} is missing and DEMO_CACHE_URL is not set`);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`download failed: ${response.status} ${url}`);
  const text = await response.text();
  JSON.parse(text); // stop the build if the download is not valid JSON
  writeFileSync(target, text);
  console.log(`downloaded ${target} (${(text.length / 1e6).toFixed(1)} MB)`);
}
