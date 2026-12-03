# SemanticSCVIVA

**scVIVA on one cell type with a semantic linear program decoder**, built on the
[SemanticSCVI fork of scvi-tools](https://github.com/zhsegal/scvi-tools-neural-nmf).

## Idea

1. **Stage 1 — niche targets from all cells.** scVI on every cell type gives each cell its neighbourhood
   composition (α) and niche-activation (η) targets, exactly as in scVIVA.
2. **Stage 2 — one cell type.** scVIVA is trained on a single cell type. Its expression decoder is replaced by K
   additive, non-negative gene programs whose gene weights are read off a gene-embedding map (Geneformer), so each
   program is a coherent, nameable gene set. scVIVA's niche and composition heads are unchanged.
3. **Spillover control.** Genes that are higher in a cell's other-type neighbours are masked out of the programs, and a
   fixed fraction of the neighbours' expression is admixed into the likelihood.

Benchmarked on human and mouse bone-marrow Xenium 5K (classical monocytes) and human spleen Xenium Prime 5K (red pulp
macrophages) against shuffled-embedding, free-linear, plain scVIVA, cNMF and LDVAE. Design and results:
[`docs/V3_TRACKING.md`](docs/V3_TRACKING.md).

## Where things live

- **Model code** is in the fork: `scvi-tools-neural-nmf/src/scvi/external/semantic_scviva/`.
- **This repo** is the analysis pipeline, `notebooks/v3/`: `prep_single_type.py` → `train_single_type.py` →
  `bench_single_type.py` → `judge_single_type.py`, plus `baselines_single_type.py` and dataset builders.

## Setup

Conda env `neural_nmf_env` (the editable `scvi-tools-neural-nmf` fork); training needs a GPU.

```python
from scvi.external.semantic_scviva import SemanticSCVIVAst
```
