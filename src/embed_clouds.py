"""Turn many point clouds into fingerprints with PointLLM's frozen 3D encoder (GPU).

Runs inside the Python 3.10 PointLLM environment (see the notebook), as a plain script:
    <venv>/bin/python src/embed_clouds.py clouds.npz fingerprints.npz

Input  clouds.npz       : "clouds" (N, 8192, 6) float32  x y z r g b, already in the unit sphere
Output fingerprints.npz : "vectors" (N, 384) float32, one fingerprint per cloud

How a fingerprint is made: the encoder (Point-BERT) cuts the cloud into 512 small patches
plus one summary token, and turns each into 384 numbers -> (513, 384). We average the
513 rows into one row of 384 numbers. Similar shapes give similar fingerprints.
The encoder is FROZEN: we only read from it, nothing in it changes.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("POINTLLM_DIR", "/kaggle/working/PointLLM"))

BATCH = 16  # clouds per GPU step; 16 x 8192 points fits easily next to the model on a T4


def main(src, dst, seed=0):
    import torch
    from pointllm_helpers import load_model

    clouds = np.load(src)["clouds"]
    print(f"{len(clouds)} clouds to embed", flush=True)
    model, _ = load_model()
    backbone = model.get_model().point_backbone
    torch.manual_seed(seed)  # the encoder picks its patch centres at random; fixed seed = repeatable

    vectors, start = [], time.time()
    for i in range(0, len(clouds), BATCH):
        batch = torch.from_numpy(clouds[i:i + BATCH]).to(model.dtype).cuda()
        with torch.inference_mode():
            tokens = backbone(batch)  # (batch, 513, 384)
        vectors.append(tokens.float().mean(dim=1).cpu().numpy())
        if (i // BATCH) % 20 == 0:
            print(f"  {i + len(batch)}/{len(clouds)}  ({time.time() - start:.0f} s)", flush=True)

    np.savez(dst, vectors=np.concatenate(vectors).astype(np.float32))
    print(f"Saved {dst}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
