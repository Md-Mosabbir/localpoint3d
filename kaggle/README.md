# Kaggle runs

One folder per notebook we run on Kaggle from the terminal. `kernel-metadata.json` says which
dataset to attach, GPU T4, internet on, private.

```bash
cp notebooks/06_finetune_head.ipynb kaggle/06_finetune_head/      # Kaggle wants the notebook next to the metadata
kaggle kernels push -p kaggle/06_finetune_head                     # upload + run on Kaggle's GPU
kaggle kernels status mosabbir76/localpoint3d-finetune-head         # running / complete / error
kaggle kernels output mosabbir76/localpoint3d-finetune-head -p results/kaggle_finetune_head   # download results
```
The notebook clones this repo from GitHub, so **push code changes to GitHub before `kernels push`**.
Token: `~/.kaggle/access_token` (never in the repo).
