# LocalPoint3D web app (Next.js, deployed on Vercel)

Same demo as `app/` (the plain-HTML backup), rebuilt in Next.js so it is easy to restyle.
It replays results precomputed by `notebooks/08_demo_cache.ipynb` on a Kaggle GPU: no server, no GPU at view time.

## What it shows
1. **Scan library**: the 30 real scans as numbered thumbnails, filter by household / outdoors & vehicles, drag or click to load.
2. **3D viewport**: three.js point cloud (3,000 points, coloured by height), reset and zoom buttons. The mouse wheel scrolls the page; Ctrl/Cmd + wheel or a pinch zooms.
3. **Recognise bar**: replays the pipeline in four steps (rainbow ring, shimmering step text, twinkling points), then shows the result.
4. **Inspector tabs**: *What is it?* (name, Bangla name, confidence, fact card, top 3, true label) and *AI chat* (three cached PointLLM answers; typed questions are matched to the closest one).
5. **Why this app exists**: PointLLM's answer on its own next to its answer with our recognition.

## Design
- From the team's Figma file (dark graphite + scanner lime), then polished with the unslop checklist (2026-11-29):
  4px spacing grid, hairline borders, lime only for the main button / selection / confidence bar,
  sentence-case labels, nothing below 12px, JetBrains Mono for figures, one easing curve.
- Kept on purpose: the rainbow ring while recognising, the step shimmer, the point twinkle, the card sweep and the bar glint.
- Breakpoints: above 1180 px three columns that fill the window; 760–1180 px the inspector moves under the viewer; below 760 px one column with a sideways scan strip.

## Layout
- `app/page.js`: the page; holds the state (which scan, which pipeline step) and passes it to the panels.
- `components/`: one file per panel (Library, PointCloudViewer, Steps, Result, Chat, Compare).
- `lib/`: loading the cache (`useDemoData.js`) and small helpers.
- `public/demo_cache.json`: the results. **Not in git** (derived from our scans). Make it with
  `python3 web/scripts/shrink_cache.py app/demo_cache.json web/public/demo_cache.json`.

## Deploy (automatic)
The GitHub repo is connected to Vercel (project `localpoint3d`, Root Directory = `web`):
**every push to `main` that changes something in `web/` rebuilds https://localpoint3d.vercel.app.**
Pushes that don't touch `web/` are skipped (`ignoreCommand` in `vercel.json`).

`public/demo_cache.json` is not in git, so before each build `scripts/fetch-cache.mjs` downloads it from
Vercel Blob (store `localpoint3d-cache`, URL in the project's `DEMO_CACHE_URL` variable).

**New results from notebook 08?** Shrink, upload over the old file, then push any change in `web/` (or Redeploy in the dashboard):
```bash
python3 web/scripts/shrink_cache.py app/demo_cache.json web/public/demo_cache.json
cd web
TOKEN=$(grep '^BLOB_READ_WRITE_TOKEN=' .env.local | cut -d= -f2- | tr -d '"')
env -u VERCEL_OIDC_TOKEN npx vercel blob put public/demo_cache.json --access public \
  --pathname demo_cache.json --content-type application/json --force --rw-token "$TOKEN"
```
Don't run `vercel deploy` inside `web/`: the project's Root Directory is `web`, so deploys are meant to come from git.

## Run on your own machine (optional)
`npm install` then `npm run dev`, open http://localhost:3000.
