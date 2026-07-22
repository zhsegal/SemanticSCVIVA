# SemanticSCVIVA

Spatial extension of **SemanticSCVI** (the semantic model) built on **scVIVA**. Two-stage,
niche-aware NMF with shared + cell-type-specific gene programs under a gene-embedding semantic prior.

- **Model code lives in the fork**, not here: `scvi-tools-neural-nmf/src/scvi/external/semantic_scviva/`
  (`SemanticSCVIVA`, `semantic_nicheVAE`). This repo is **analysis only** (notebooks + thin helpers).
- Progress: log significant changes to Notion per the protocol in root `../.claude/CLAUDE.md`
  → this project's page id is `38b57932-739c-816e-b1f1-c1104f7b7814`.
  Fork-side edits under `src/scvi/external/semantic_scviva/` belong to **this** project — log them here.

## Architecture (recap)

- **Two-stage**: (1) `SemanticSCVI` trained on expression → its latent is written to `obsm["X_scVI"]`
  and seeds scVIVA's niche-activation (η) and composition (α) targets, replacing scVI/SCANVI;
  (2) `SemanticSCVIVA.from_semantic_scvi` warm-starts the decoder and trains the joint model.
- **Expression arm** = positive linear NMF decoder (`softplus` weights) + semantic prior
  (centroid/geometric) + decorrelation, over a **structured latent** `n_latent × (1 + n_labels)`
  (shared block + one block per cell type).
- **Gate** (`gate_mode`): `"soft"` (learned softmax over type-blocks, default), `"hard"`
  (label one-hot — each cell uses shared + its own block), `"soft_label_blend"`.
- **Spatial arms** = scVIVA's `NicheDecoder` (η, masked by composition) + `DirichletDecoder` (α),
  unchanged, fed the un-expanded `n_latent` latent.
- Warmup: semantic loss off for the first `warmup_epochs` (`SemanticWarmupCallback`), KL warmup via `n_epochs_kl_warmup`.

## Required AnnData layout

- counts in `X` (and ideally `layers["counts"]`), `obs["cell_type"]`, `obs["sample"]` (spatial slide/donor),
  `obsm["spatial"]` (2D coords). Optional `batch_key`.

## Typical workflow

```python
import sys; sys.path.insert(0, "../../scvi-tools-neural-nmf/notebooks")  # benchmark_helpers
from benchmark_helpers import train_or_load_semantic_scviva
stage1, model = train_or_load_semantic_scviva(
    adata, semantic_map, cache_dir=CACHE, force_train=False,
    max_epochs=200, warmup_epochs=20, labels_key="cell_type", sample_key="sample",
    n_latent=10, gate_mode="soft", coherence_weight=2000.0, loss_mode="geometric",
)
model.get_loadings()             # genes × (shared + per-cell-type) factors
model.predict_neighborhood()     # α̂
model.predict_niche_activation() # η̂
```

## Notebooks

- `notebooks/01_simulation.ipynb` — ground-truth simulation (shared + type-specific programs, spatial
  domains, semantic-consistent gene embeddings); recovers loadings/gate/α/η; ablations (soft vs hard,
  ±semantic, ±spatial, vs plain SemanticSCVI).
- `notebooks/02_open_dataset.ipynb` — real spatial data end-to-end + the reference notebook's
  `SemanticBenchmark` run comparing **pre-spatial** (`SemanticSCVI`) vs **post-spatial** (`SemanticSCVIVA`).

## Execution

- Conda env `neural_nmf_env` (editable `scvi-tools-neural-nmf` fork). Run training on a **GPU kernel**.
- Don't execute notebooks on CPU here; edit and hand back to the user. CPU thread thrashing on this
  box is severe — for any CPU sanity check set `torch.set_num_threads(1)` / `OMP_NUM_THREADS=1`.
- ⚠️ **Login node is fragile.** Heavy jobs AND big/expensive Bash commands (recursive find/rg over the
  whole tree, huge reads) can crash the login kernel and lock the user out for a long time. Keep
  commands cheap+scoped; hand heavy runs to the user's GPU kernel.

## Git

- Repo: `git@github.com:zhsegal/SemanticSCVIVA.git`, branch `main`. Commit via
  `bash ../scripts/gitsave.sh "<msg>" <files...>` (explicit paths only; never `-A`).
