"""Turn the files listed in data/dataset/manifest.csv into 8,192-point clouds for training.

Plain numpy + trimesh (no torch), so it runs on any CPU: laptop, Colab or Kaggle.

One mesh -> several "views". A view = a fresh random set of 8,192 surface points, turned
to a random direction around the vertical axis (and tilted a little). The model sees the
same object in many slightly different ways, so it has to learn the SHAPE instead of
memorising one exact set of points. This is called data augmentation.
"""
import os

import numpy as np

from pc_io import load_points, sample_surface

N_POINTS = 8192  # what PointLLM's encoder was trained on
GREY = 0.5


def rotation_x(deg):
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def rotation_y(deg):
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def rotation_z(deg):
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


Z_UP_TO_Y_UP = rotation_x(-90)  # our Blender-exported real scans are Z-up; TripoSR meshes are Y-up


def load_surface(path):
    """Load a file once. Returns a function sample(n, seed) -> (xyz, rgb or None)."""
    import trimesh
    mesh = trimesh.load(path, force="mesh", process=False)
    if len(mesh.faces) > 0:
        return lambda n, seed: sample_surface(mesh, n, seed)[:2]
    xyz, rgb, _ = load_points(path)  # a plain point cloud: pick n of its points instead
    def pick(n, seed):
        idx = np.random.default_rng(seed).choice(len(xyz), n, replace=len(xyz) < n)
        return xyz[idx], (rgb[idx] if rgb is not None else None)
    return pick


def normalise(xyz):
    """Centre the cloud on (0, 0, 0) and shrink/grow it so the farthest point is at distance 1."""
    xyz = xyz - xyz.mean(axis=0)
    return xyz / np.max(np.linalg.norm(xyz, axis=1))


def make_views(path, n_views, seed, z_up=False, augment=True, colour="grey", max_tilt=10):
    """n_views clouds of shape (N_POINTS, 6) = x y z r g b from one file."""
    sample = load_surface(path)
    rng = np.random.default_rng(seed)
    views = []
    for v in range(n_views):
        xyz, rgb = sample(N_POINTS, seed * 1000 + v)
        xyz = np.asarray(xyz, dtype=np.float32)
        if z_up:
            xyz = xyz @ Z_UP_TO_Y_UP.T
        if augment:
            turn = rotation_y(rng.uniform(0, 360))  # spin around the vertical axis
            tilt = rotation_x(rng.uniform(-max_tilt, max_tilt)) @ rotation_z(rng.uniform(-max_tilt, max_tilt))
            xyz = xyz @ (tilt @ turn).T
        xyz = normalise(xyz)
        if colour == "grey" or rgb is None:
            rgb = np.full_like(xyz, GREY)
        views.append(np.concatenate([xyz, np.asarray(rgb, dtype=np.float32)], axis=1))
    return np.stack(views).astype(np.float32)


def build_clouds(rows, dataset_dir, views_per_split, colour="grey", seed=0, workers=4):
    """Make all clouds for a manifest table.

    rows            : pandas DataFrame with columns path, source, split, cls, group
    views_per_split : e.g. {"train": 10, "val": 2, "test": 10}
    Returns (clouds (M, 8192, 6), info) where info has one row per cloud (file, class, split, view).
    """
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd

    jobs = [(os.path.join(dataset_dir, r.path), views_per_split[r.split], seed + i, r.source == "real", colour)
            for i, r in enumerate(rows.itertuples())]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_job, jobs, chunksize=4))

    info = []
    for r, views in zip(rows.itertuples(), results):
        for v in range(len(views)):
            info.append({"path": r.path, "group": r.group, "cls": r.cls, "split": r.split,
                         "source": r.source, "view": v})
    return np.concatenate(results), pd.DataFrame(info)


def _job(args):
    path, n_views, seed, z_up, colour = args
    return make_views(path, n_views, seed, z_up=z_up, augment=True, colour=colour)
