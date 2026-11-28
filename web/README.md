# LocalPoint3D web app (Next.js, deployed on Vercel)

Same demo as `app/` (the plain-HTML backup), rebuilt in Next.js so it is easy to restyle.
It replays results precomputed by `notebooks/08_demo_cache.ipynb` on a Kaggle GPU: no server, no GPU at view time.

## Layout
- `app/page.js`: the page; holds the state (which scan, which pipeline step) and passes it to the panels.
- `components/`: one file per panel (Library, PointCloudViewer, Steps, Result, Chat, Compare).
- `lib/`: loading the cache (`useDemoData.js`) and small helpers.
- `public/demo_cache.json`: the results. **Not in git** (derived from our scans). Make it with
  `python3 web/scripts/shrink_cache.py app/demo_cache.json web/public/demo_cache.json`.

## Deploy
From this folder, with the Vercel CLI logged in:
```bash
npx vercel deploy --prod
```
The CLI uploads this folder **including** `public/demo_cache.json` (`.vercelignore` doesn't list it), and Vercel builds it.
The GitHub repo is deliberately *not* connected to Vercel: a build from git would have no cache file.

## Run on your own machine (optional)
`npm install` then `npm run dev`, open http://localhost:3000.
