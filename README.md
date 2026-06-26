# SemanticSCVIVA

Spatial extension of the **semantic model** ([SemanticSCVI](https://github.com/zhsegal/scvi-tools-neural-nmf)),
built on **scVIVA**. A two-stage, niche-aware NMF model that learns interpretable gene
programs — shared across cell types plus cell-type-specific — constrained by gene-embedding
semantic priors, jointly with spatial neighborhood structure.

## Idea

1. **Stage 1 — semantic seed.** Train `SemanticSCVI` on the expression; its latent replaces
   scVIVA's scVI/SCANVI embedding and seeds the niche-activation (η) and composition (α) targets.
2. **Stage 2 — joint spatial model.** Warm-start a joint model whose expression arm is the
   semantic NMF decoder over a **structured latent** of size `n_latent × (1 + n_cell_types)`
   (a shared block + one soft/hard-gated block per cell type), retrained alongside scVIVA's
   niche and composition arms.

## Where things live

- **Model code** lives in the fork: `scvi-tools-neural-nmf/src/scvi/external/semantic_scviva/`
  (`SemanticSCVIVA`, `semantic_nicheVAE`). This repo holds the **analysis**.
- `notebooks/01_simulation.ipynb` — ground-truth simulation + recovery / ablations.
- `notebooks/02_open_dataset.ipynb` — real spatial data end-to-end + pre-vs-post-spatial benchmark.

## Setup

Conda env `neural_nmf_env` (the editable `scvi-tools-neural-nmf` fork). Run training on a GPU kernel.

```python
from scvi.external import SemanticSCVIVA
```
