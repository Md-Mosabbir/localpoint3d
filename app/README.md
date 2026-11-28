# LocalPoint3D demo app

A single web page that replays results precomputed by `notebooks/08_demo_cache.ipynb` (Kaggle GPU):
our recognition (class, confidence, top-3) and PointLLM's answers before and after we give it our recognition.
No GPU, no internet needed (three.js is in `vendor/`).

## Run
```bash
cd app
python3 -m http.server 8000      # then open http://localhost:8000
```
`demo_cache.json` must sit next to `index.html` (download it from the Kaggle run's output).
It contains point clouds derived from our scans, so it stays out of git (Drive / Kaggle only).

## Share with a public link (ngrok)
One-time setup:
```bash
sudo snap install ngrok                   # or download from ngrok.com
ngrok config add-authtoken <YOUR_TOKEN>   # from dashboard.ngrok.com -> Your Authtoken
```
Then, while the server above runs, in a second terminal:
```bash
ngrok http 8000                            # prints a https://....ngrok-free.app link anyone can open
```

## Demo flow
1. Pick a scan (or drag it onto the viewer) → it spins in 3D.
2. **Recognise this object** → the pipeline steps tick off → name, Bangla name, confidence, top-3, fact card.
3. **Ask about it** → PointLLM's answers given our recognition; "What does PointLLM say on its own?" shows the before.
4. **Why this app exists** → PointLLM alone vs with LocalPoint3D, side by side.
