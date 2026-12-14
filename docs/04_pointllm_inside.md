# 04 · PointLLM from the inside

**Why read this.** PointLLM is the one big model in the project. We use it in two ways: as a **talking model**
(ask it "What is this?") and as a **fingerprint machine** (read only its 3D encoder). To explain the results you need
to know which part does what, why our code runs it in such a roundabout way, and why its answers change between
runs.

> **What we can and can't verify.** Our repo only *calls* PointLLM; its code lives in the separate repository
> https://github.com/InternRobotics/PointLLM, which the notebooks clone at run time. Facts marked **(paper)** come
> from the PointLLM / Point-BERT papers and are not checked against code in this repo. Facts marked with a file
> name are in our code or notes.

---

## 1 · The three parts

```
 cloud (8192, 6)                                  question text
     │                                                 │
     ▼                                                 ▼
 Point-BERT encoder ──(513, 384)──► projector ──► "point tokens" ─┐
 (3D transformer)                    (small MLP)                    ├─► Vicuna-7B ──► answer text
                                                   text tokens ────┘   (language model)
```

From `journal/02_pointllm.md`:

- "A point encoder (Point-BERT) turns the cloud into tokens."
- "A projector maps those tokens into the LLM's embedding space."
- "The LLM is Vicuna/LLaMA-7B."
- Trained on **Objaverse** objects with Cap3D-style captions plus instruction data; **not** on ModelNet40/ShapeNet.
- We use `RunsenXu/PointLLM_7B_v1.2`, the latest released checkpoint. PointLLM-V2 (TPAMI 2025) has released only its
  training annotations, not weights (`journal/02_pointllm.md`, `CLAUDE.md`). If V2 weights appear, the switch is
  `MODEL_NAME` in `src/pointllm_helpers.py`.

### 1a · Point-BERT, the 3D encoder

What we can see in our code: `pointllm_helpers.py:embed` calls

```python
tokens = model.get_model().point_backbone(pc)[0]  # (513, 384)
return tokens.float().mean(dim=0).cpu().numpy()
```

so the encoder (`point_backbone`) turns one cloud into **513 tokens × 384 numbers**. Notebook 06's text
(`notebooks/make_06_finetune_head.py`, Part C) explains that as "512 small patches plus one summary token".

How it works inside **(paper; Point-BERT, Yu et al., CVPR 2022)**:

1. **Patches.** Farthest point sampling picks 512 well-spread centres; each centre takes its nearest neighbouring
   points as one patch (a local piece of surface).
2. **Mini-PointNet.** A tiny network turns each patch's points into one vector. A PointNet looks at every point on
   its own, then takes the maximum over the points, so the order of points doesn't matter.
3. **Transformer.** The 512 patch vectors, plus a position code for where each patch sits and one extra summary
   ("class") token, go through a stack of transformer layers (the paper's standard setting is 12) where every patch
   can look at every other.
4. **Masked pre-training.** Point-BERT was taught by hiding some patches and asking the network to predict them, the
   3D version of BERT's "fill in the missing word". This needs no labels, which is why it learns general shape parts.

`journal/05_near_ood_mcq.md` adds: PointLLM's Point-BERT "was pretrained with ULIP-2, but no matching text head is
released", so we can't use it CLIP-style to score class names directly.

The exact patch size, layer count and pre-training details of the *PointLLM* copy of Point-BERT are not visible in our
repo. If a teacher asks, say "from the paper" or check the PointLLM repository's config.

### 1b · The projector and "point tokens"

The projector is a small network that turns each 384-number Point-BERT token into a vector of the size Vicuna uses
for its own word tokens, so the language model can read 3D patches as if they were words. Its exact layer sizes are
**not in our code**; for Vicuna-7B the word-vector size is 4,096 **(paper/model card, not checked here)**.

In the prompt, the cloud is represented by a run of special placeholder tokens that the model later swaps for the
projected point tokens. Our code builds that prompt in `pointllm_helpers.py:_conversation`:

```python
patch = cfg["default_point_patch_token"] * cfg["point_token_len"]
if use_start_end:
    qs = cfg["default_point_start_token"] + patch + cfg["default_point_end_token"] + "\n" + prompt
else:
    qs = patch + "\n" + prompt
conv.append_message(conv.roles[0], qs)       # USER: <point tokens> + question
conv.append_message(conv.roles[1], None)     # ASSISTANT: (to be written)
```

The template is `conv_templates["vicuna_v1_1"]`: system text, `USER: …`, `ASSISTANT:` (docstring of `_conversation`).

Journal 08 notes the projector can be trained alone (`tune_mm_mlp_adapter`, saves `point_proj.bin`), "a small,
Kaggle-sized option" for after the demo (`journal/08_known_unseen_and_next_steps.md`). We have **not** done it.

### 1c · Vicuna-7B, the language model

A 7-billion-parameter chat model (a fine-tuned LLaMA). It writes the answer one token at a time; each step it gives
a score (logit) for every token in its vocabulary and picks one. It knows a lot of English words for objects, but it
only learned to connect 3D shapes to words from PointLLM's Objaverse training captions. If a "rickshaw" shape never
appeared there with that word, it falls back to the nearest familiar thing: a tubewell became "a toy gun"
(`presentation/README.md`).

---

## 2 · How our code talks to PointLLM

### 2a · Why a separate Python (the `uv` venv)

`journal/02_pointllm.md`: PointLLM was tested on Python 3.10, PyTorch 2.0.1 and an old Transformers. Colab and
Kaggle run a newer Python. So every notebook builds a separate **Python 3.10 environment with `uv`** and installs
PointLLM there, for example in `notebooks/make_09_known_objects.py`:

```python
if not os.path.isdir(POINTLLM_DIR):
    !git clone --depth 1 https://github.com/InternRobotics/PointLLM.git {POINTLLM_DIR}
!pip install uv
if not os.path.isdir(VENV):                       # safe to run twice
    !uv venv --python 3.10 {VENV}
!cd {POINTLLM_DIR} && uv pip install --python {PY} "torch==2.0.1" "numpy<2"
!cd {POINTLLM_DIR} && uv pip install --python {PY} -e . "torch==2.0.1" "numpy<2"
```

`"torch==2.0.1"` is repeated on purpose: the notebook explains that without it "the second command quietly swaps in
the newest torch".

The notebook's own kernel never imports torch or PointLLM (`CLAUDE.md`, "Don't import torch/pointllm in Colab's own
kernel"). That's also why `preprocess` and `preview` in `pointllm_helpers.py` stay free of torch: they must run in the
notebook's normal Python.

### 2b · The background worker (`src/pointllm_worker.py`)

Loading a 7B model takes minutes (~14 GB download on the first run, notebook 06 Part C). So we load it **once** in a
background program and send it many requests. The notebook starts the worker with the venv's Python and talks to it
through stdin/stdout, **one JSON object per line** ("JSON lines"):

```
notebook → worker : {"path": "...", "prompt": "What is this?", "rotation": "None", "colour": "original",
                     "floor": "kept", "specks": "kept", "seed": 0, "sample": false}
worker → notebook : @@RESULT@@{"answer": "...", "has_color": true}
```

(from the worker's docstring). Two more tasks, chosen with `"task"`:

- `"score"`: `{"task": "score", ..., "answers": ["A teapot.", "A vase."]}` → `{"scores": [[log_prob, n_tokens], ...]}`
- `"embed"`: `{"task": "embed", ...}` → `{"vector": [384 numbers]}`

A path like `"fake:sphere"` or `"fake:noise"` is a **blind input** (a made-up cloud, no object), used to measure what
the model says when there's nothing to see.

Key lines of the worker:

```python
model, tokenizer = load_model()
print("@@READY@@", flush=True)                       # the notebook waits for this line
cache = {}  # (path, rotation, colour, floor, specks) -> preprocessed points
for line in sys.stdin:
    req = json.loads(line)
    ...
    print("@@RESULT@@" + json.dumps(res), flush=True)
```

- The **markers** `@@READY@@` / `@@RESULT@@` let the notebook skip the model's own log lines.
- The **cache** means three questions about one scan preprocess it only once.
- Errors are caught and sent back as `{"error": ...}`, so one bad file doesn't kill a long run.

The notebook side (from `notebooks/make_09_known_objects.py`):

```python
worker = subprocess.Popen([PY, "-u", f"{REPO_DIR}/src/pointllm_worker.py"], cwd=POINTLLM_DIR, env=env, text=True,
                          bufsize=1, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
for line in worker.stdout:
    if "@@READY@@" in line:
        break
...
worker.stdin.write(json.dumps(request) + "\n"); worker.stdin.flush()
for line in worker.stdout:
    if line.startswith("@@RESULT@@"):
        res = json.loads(line[len("@@RESULT@@"):])
```

For fingerprints of many clouds at once, notebooks 06/09/10 skip the worker and run `src/embed_clouds.py` in the
venv instead: it reads `(N, 8192, 6)` clouds from an `.npz`, runs the encoder in batches of 16, and saves
`(N, 384)` vectors. The encoder run and the worker run **one after the other, never together**, because one T4
can't hold two 7B models (`CLAUDE.md`).

### 2c · Loading the model on a T4 (`pointllm_helpers.py:load_model`)

```python
dtype = torch.float16  # T4 has no bfloat16 support
model = PointLLMLlamaForCausalLM.from_pretrained(
    model_name, low_cpu_mem_usage=True, use_cache=True,
    torch_dtype=dtype, device_map={"": 0})        # stream weights straight to the GPU
```

If that fails, it retries with `.cuda()`. Float16 halves memory: "7B in float16 needs about 14 GB of GPU memory,
which fits a free T4 (15 GB)" (`journal/02_pointllm.md`).

### 2d · Three ways we use the model

| Function | What it returns | Used for |
|---|---|---|
| `pointllm_helpers.py:ask` | generated text | open questions (notebooks 01, 08, 09, 10) |
| `pointllm_helpers.py:score_answers` | `(log_prob, n_tokens)` per given answer | multiple choice (notebooks 03, 04) |
| `pointllm_helpers.py:embed` / `embed_clouds.py` | `(384,)` fingerprint | OOD distance (03, 04), head training (06–10) |

**Multiple choice without letting it write.** `score_answers` feeds "prompt + answer" through the model once per
option and adds up the log-probabilities of the answer's tokens:

```python
log_probs = logits[len(prompt_ids) - 1:-1].log_softmax(dim=-1)
token_log_probs = log_probs[torch.arange(len(answer_ids)), torch.as_tensor(answer_ids).cuda()]
results.append((float(token_log_probs.sum()), len(answer_ids)))
```

The slice starts one position early because "the logits at position i predict token i+1" (code comment). The
docstring gives the reasons for scoring instead of asking for a letter: "LLMs prefer some letters whatever the
options are, and generating is ~10x slower". Longer answers get a lower summed score, which is why options are kept to
1–2 words; dividing by length was tried and "favoured the longest option" (`CLAUDE.md`, 2026-10-31).

---

## 3 · Why PointLLM is random, and how seeds fix it

You might expect the same scan and the same question to give the same answer, especially with greedy decoding
(always pick the most likely next token). It doesn't. The reason is in the **encoder**, not the language model:
Point-BERT's farthest point sampling **starts at a random point** (`torch.randint` in
`pointllm/model/pointbert/misc.py`, `CLAUDE.md`). A different start gives slightly different patch centres → slightly
different tokens → sometimes a different answer.

How big is the effect? `journal/02_pointllm.md`: "The same input on 18 Oct and 21 Oct gave the same text for only 3 of 51 answers, and
correctness flipped for 6 of 51." The `ask` docstring says the same: "48 of 51 answers changed".

The fix in `pointllm_helpers.py:ask` (and in `score_answers` and `embed`):

```python
torch.manual_seed(seed)  # fixes PointLLM's random grouping (and sampling, if on)
with torch.inference_mode():
    out = model.generate(input_ids, point_clouds=pc, max_length=2048, stopping_criteria=[stopping], **kw)
```

- A **fixed seed** makes one call repeatable.
- **Several seeds** (`SEEDS_TO_TRY = [0, 1, 2]`, `ASK_SEEDS`, `SEEDS`) measure how stable an answer is. A result that
  holds over all seeds is worth more than a lucky one.
- Runs before 2026-10-21 had no seed, so they can't be reproduced exactly (`CLAUDE.md`).

`sample=True` switches on real sampling (`temperature=1.0, top_k=50, top_p=0.95`); the default is greedy
(`do_sample=False`).

Our own preprocessing has the same issue and the same cure: `pointllm_helpers.py:farthest_point_sample` and
`finetune_data.py:make_views` take a `seed` argument.

---

## 4 · Honest limitations

- **Orientation matters and isn't settled.** PointLLM was trained on Objaverse; our PLY scans are Z-up, OBJ scans Y-up
  (`CLAUDE.md`). Notebooks rotate Z-up files by `"-90 deg about X"`. An older line in `journal/02_pointllm.md` still
  says "iPhone scans are Y-up"; `CLAUDE.md` corrected that for PLY files (checked on all 17 scans, 2026-10-18).
- **Colour matters a lot.** Notebook 09 found PointLLM right on 65 % of everyday answers in colour vs 41 % in grey
  (`journal/08_known_unseen_and_next_steps.md`). Most of our real meshes lost their colour in Blender, which is why
  the head is trained and tested in grey (`CLAUDE.md`).
- **We never changed PointLLM.** Everything we "trained" sits outside it (the head). Projector-only training and LoRA
  are listed as options, not done (`journal/08_known_unseen_and_next_steps.md`, "Options after the demo").
- **Averaging tokens loses layout.** The fingerprint keeps which kinds of patches exist, not where they are.
