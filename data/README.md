# Scans: how to capture, name and store them

Scans are **not** stored in git (too big). They live in the shared Google Drive folder **`My Drive/Models`**, in subfolders: `cleared_test_data/` (cleaned everyday scans), `cleaned_bd/near_ood_set/` and `cleaned_bd/far-OOD Ply/` (cleaned Bangladeshi objects), `ply/` and `Scans in OBJ format/`. Teammates add a shortcut to it in *My Drive*, so the notebooks find it at `/content/drive/MyDrive/Models` for everyone.

## Folders and file names

One folder per object, files named `<Object>_<take>`:

```
Models/
├── Chair/      Chair_1.ply … Chair_8.ply
├── Cup/        Cup_1.ply … Cup_4.ply
├── Keyboard/   Keyboard_1.ply … Keyboard_3.ply
└── Table/      Table_1.ply, Table_2.ply
```

When we scan the same object with both methods, add the method: `Rickshaw/Rickshaw_lidar_1.ply`, `Rickshaw/Rickshaw_photo_1.obj`.

**Hand-cleaned copies** (floor and background deleted in CloudCompare / Blender) go in the matching cleaned folder (`My Drive/Models/cleared_test_data` or `My Drive/Models/cleaned_bd/...`), with `_cleaned` at the end of the name: `Chair_01_cleaned.ply`. The notebook reads that as object = chair, take = 1, version = cleaned, so cleaned and raw results line up (`01` and `1` count as the same take). Never overwrite the raw scans.

The notebooks search all subfolders. They read object / method / take from the file name and put them in the results CSV, so stick to this pattern. A local copy lives in `data/Models/`, which git ignores.

## Capturing with Scaniverse

- Export as **Mesh → PLY or OBJ**, with colour. Not the Gaussian splat; our loader rejects it.
- An **OBJ** comes with a `.mtl` file and a texture image. Upload all of them to the same folder, or the colour is lost.
- **Crop** the scan in the app before exporting (remove ground, people, other objects).
- Scan each object with **both** methods (LiDAR and photo), and if possible **2 takes** of each, so we can tell "method difference" from "random take-to-take difference".
- Walk a full slow loop around the object.
- Overcast / shade is better than harsh sun.
- Shiny metal and thin rods (spokes!) are hard for both methods. Note in the journal what got lost.

## Log

Write one line per capture session in `journal/01_scaniverse_lidar_vs_photogrammetry.md`: date, who, objects, phone model, conditions.

## Known and unseen objects (notebooks 09 and 10)

Scans for the forgetting check (`known/`, objects PointLLM already knows) and the unseen-object test (`unseen/`, e.g. a boti) go in one folder per class, uploaded as the Kaggle dataset `localpoint3d-new-scans`. What to scan, how many, naming and upload steps: [`kaggle/README.md`](../kaggle/README.md#run-guide-notebooks-09-known-objects-and-10-unseen-objects). Accepted answer words per class: `known_objects.csv`, `unseen_objects.csv`.
