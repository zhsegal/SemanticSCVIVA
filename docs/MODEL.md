# SemanticSCVIVA — Implementation Handoff

A self-contained technical brief on how the model is implemented, in concept and
practice. Everything below is verified against the source in the fork.

## Where the code lives

Model code is **not** in this analysis repo — it's in the fork:

```
scvi-tools-neural-nmf/src/scvi/external/semantic_scviva/
  _model.py       SemanticSCVIVA  (subclass of SCVIVA)
  _module.py      semantic_nicheVAE  (subclass of nicheVAE)  ← the real logic
  _components.py  GateHead + re-exports of scVIVA components
  _constants.py   re-exports SCVIVA keys
```

Bases it builds on (also in the fork):
- `scvi/external/scviva/_module.py` → `nicheVAE` (scVIVA module: niche + composition decoders).
- `scvi/external/scviva/_model.py` → `SCVIVA` (preprocessing, setup, predict_*).
- `scvi/model/_semantic_scvi.py` → `SemanticSCVI` (Stage-1 model, subclass of `LinearSCVI`) + `SemanticWarmupCallback`.
- `scvi/module/_vae.py` → `SemanticLDVAE` (Stage-1 module; the semantic linear decoder + semantic loss were ported from here).

---

## 1. Concept

SemanticSCVIVA is a **two-stage, niche-aware NMF** for spatial transcriptomics. It marries
two ideas:

1. **SemanticSCVI** — a linearly-decoded VAE (NMF-like) whose gene loadings are regularized
   by a **gene-embedding semantic prior**, so factors correspond to coherent gene programs.
2. **scVIVA** — a spatial VAE with two extra decoder arms predicting each cell's
   **neighborhood composition (α)** and **niche activation (η)** from its latent.

SemanticSCVIVA replaces scVIVA's nonlinear expression decoder with the semantic **positive
linear NMF decoder**, and feeds that decoder a **structured latent** = a shared block + one
block per cell type, each type-block scaled by a per-cell **gate**. The spatial arms are kept
unchanged and fed the *un-expanded* latent.

Goal: decompose expression into (a) **shared programs** common to all cell types and
(b) **cell-type-specific programs**, while remaining spatially aware (the latent must also
explain who your neighbors are and what they express).

---

## 2. The structured latent (the central trick)

The encoder produces an ordinary `n_latent`-dim latent `z` (the **shared block**). Before
expression decoding, `z` is expanded to `n_latent * (1 + n_labels)`:

```
z_eff = concat( z, g_1·z, g_2·z, ..., g_T·z )
```

where `T = n_labels` (number of cell types) and `g_t` is a scalar per-cell gate weight for
type `t`. Implemented in `_assemble_z_eff` (`_module.py`):

```python
blocks = g.unsqueeze(-1) * z.unsqueeze(-2)   # (..., T, n_latent)
z_eff  = cat([z, blocks.reshape(..., T*n_latent)], dim=-1)
```

So **every type-block is the same `z` rescaled by its gate**. The decoder's loadings differ
per block, so the same latent coordinates pick up different gene programs depending on cell
type. The shared block (gate-free) is always active; type-blocks fire selectively.

Crucially: **only the expression decoder sees `z_eff`.** The encoder, KL, library, and the
two spatial decoders all use the plain `z`. So latent dimensionality, the prior, and niche
targets are unchanged vs scVIVA.

---

## 3. The gate (`_compute_gate` in `_module.py`)

Per-cell weights over the `T` type-blocks, shape `(..., T)`. Three `gate_mode`s:

- **`"hard"`** — `g = one_hot(y)`. Each cell uses shared block + its own type-block only.
  Requires labels. *Default for the model (`SemanticSCVIVA.__init__`), and the intended
  pairing with `shared_invariance_weight`.*
- **`"soft"`** — `g = softmax(logits / temperature)`. Logits come from the model's
  **classifier** if `tie_gate_to_classifier=True` and a classifier exists; otherwise from a
  small `GateHead` (linear `n_latent → n_labels`, in `_components.py`). *Default in the helper
  / module signature.*
- **`"soft_label_blend"`** — soft gate blended with the label one-hot for labeled cells:
  `(1-β)·soft + β·one_hot`, `β = gate_blend_label`. Unlabeled cells stay fully soft.

`gate_temperature` sharpens/softens the softmax. `_broadcast_gate` handles the extra leading
`n_samples` dim during multi-sample inference.

Note the **classifier exists only when `semisupervised=True`** (it lives in `nicheVAE`). The
model defaults to `semisupervised=False`, so with `tie_gate_to_classifier=True` and no
classifier, soft modes fall back to the `GateHead`.

---

## 4. The expression arm — positive linear NMF + semantic prior

The decoder is swapped for `LinearDecoderSCVI(n_latent_expanded, n_input, ...,
weights_positive=True)`. This is the SemanticLDVAE-style decoder: one linear layer,
`softplus`-positive weights, optional decoder BatchNorm, no bias by default.

**Effective loadings** `W` (`_get_effective_loadings`), shape `(n_genes, n_latent*(1+T))`:

```
W = softplus(raw_weight) * (bn.gamma / sqrt(bn.running_var + eps))
```

(the BN scale folds into the loadings so `get_loadings()` returns interpretable gene×factor
weights).

Generative flow (`generative`):
1. `niche_input = z` (un-expanded, possibly + cont covs).
2. `gate = _compute_gate(z, y)`; `z_eff = _assemble_z_eff(z, gate)`.
3. `px_scale, px_r, px_rate, px_dropout = decoder(dispersion, z_eff, size_factor, batch_index, ..., y)`.
4. Build `px` (NB by default; ZINB/Poisson supported). `pz` = N(0,1) unless `prior_mixture`.
5. Compute the two spatial distributions from `niche_input` (see §5).
6. Return dict including `GATE_KEY: gate`.

Only `batch_representation="one-hot"` is supported (it raises otherwise) — the linear semantic
decoder needs one-hot batch.

---

## 5. The spatial arms (inherited from scVIVA, unchanged)

`nicheVAE` adds two decoders, both fed the **un-expanded `z`** (`niche_input`):

- **`composition_decoder`** (`DirichletDecoder`) → `niche_composition`, a Dirichlet over the
  `T` cell types = predicted **neighborhood composition α**. Not batch-corrected by design.
- **`niche_decoder`** (`NicheDecoder`) → `(niche_mean, niche_variance)` = predicted
  **niche activation η** (per-cell-type mean latent of the neighborhood). Likelihood is
  Gaussian (default) or Poisson.

**Targets** are precomputed into `adata` by `SCVIVA.preprocessing_anndata`:
- `get_niche_indexes` — per-sample kNN (`k_nn=20`) over `obsm["spatial"]`; neighbors restricted
  within `sample_key`.
- `get_neighborhood_composition` → `obsm["niche_composition"]` (α target, convex vector of
  neighbor cell-type fractions).
- niche-activation target `obsm["niche_activation"]` (`Z1_MEAN_CT_KEY`) — per-cell-type mean
  of the **Stage-1 expression embedding** (`X_scVI`) over the neighborhood. **This is the key
  coupling: scVIVA normally seeds these from scVI/SCANVI; here they're seeded from
  SemanticSCVI's latent.**

`setup_anndata` registers all of these as `ObsmField`s.

---

## 6. Loss (`semantic_nicheVAE.loss`)

Starts from `nicheVAE.loss` (the full scVIVA loss):
- cell reconstruction (NB NLL) × `cell_rec_weight`
- masked niche-activation NLL + Dirichlet composition NLL, both × `spatial_weight`
- KL(z) × `latent_kl_weight` (with KL warmup)
- (+ classification loss if `semisupervised`)

Then **adds** semantic-NMF regularizers (`extra`):

1. **Decorrelation** (`decorrelation_loss_weight`, default 120): off-diagonal of the
   normalized gene-loading Gram matrix, `clamp(mean(off_diag²), min=min_cor)`. Pushes factors
   apart. Computed on `softplus(raw weight)`.
2. **Semantic prior** (`coherence_weight`, gated by `semantic_loss_scale`): `_semantic_loss(W)`.
   - `loss_mode="geometric"` (default): isometry between factor-space and gene-embedding
     cosine-similarity matrices, on an importance-sampled subset of `n_gene_sample` genes
     (sampling ∝ embedding norm). MSE (or Huber) of `sim_W` vs `sim_S`.
   - `loss_mode="centroid"`: each factor's gene-probability-weighted centroid in embedding
     space; minimizes within-factor embedding spread.
3. **Type-block sparsity** (`type_block_sparsity_weight`, default 0): L1 on the type-block
   columns of `W` only (`W[:, n_latent:]`). A program common to all types is cheap in the
   always-on shared block but costs `T×` if replicated across type-blocks — so this routes
   common programs into the shared block, leaving type-specific signal in type-blocks.
4. **Shared invariance** (`shared_invariance_weight`, default 0, gated by `semantic_loss_scale`):
   penalizes mean-squared Pearson correlation between the **shared latent `z`** and the
   cell-type label one-hot (`_shared_invariance_loss`). Drives the shared block to be
   type-agnostic. Intended with `gate_mode="hard"` and `semisupervised=False` (so no
   mixture-prior/classifier fights it).
5. **Gate entropy** (`gate_entropy_weight`, default 0): *negative* entropy of the batch-marginal
   gate → encourages using all type-blocks, resists collapse. Uses marginal (not per-cell)
   entropy so it doesn't force per-cell uniformity.

Final: `loss = base_loss + extra` (set via `object.__setattr__` because `LossOutput` is a
frozen flax dataclass).

---

## 7. Two-stage workflow & warm start

**Stage 1** — train `SemanticSCVI` (linear semantic VAE) on expression only. Its latent is
written to `adata.obsm["X_scVI"]` and seeds the scVIVA niche targets.

**Stage 2** — `SemanticSCVIVA.from_semantic_scvi(stage1, adata, semantic_map=...)`:
- Builds the model, then `_warm_start_from_semantic_scvi` copies the Stage-1 decoder into the
  new structured decoder.
- `_expand_dual_linear`: copies Stage-1's `(n_genes, n_latent)` positive layer into the
  **shared block** columns; if `init_type_blocks="shared"` (default), **also copies it into
  every type-block** (so type-blocks start as clones of the shared program and differentiate
  during training). Same for the dropout decoder, plus decoder BatchNorm and `px_r` when shapes
  match.
- Encoder warm-start is **off by default** (`warm_start_encoder=False`) — architectures differ
  (BN/LN, split vs fused dist heads); when on, it's best-effort `strict=False` with a fused
  mean/var head copy.

`preprocess_with_semantic_scvi` is the convenience path: writes Stage-1 latent into `adata`
(with a cell-count/order guard) and calls `preprocessing_anndata` in one shot.

**Warmup** (`train`): `SemanticWarmupCallback(warmup_epochs)` sets `semantic_loss_scale` to 0
for the first `warmup_epochs` (semantic + shared-invariance losses off), then 1. Separately,
`n_epochs_kl_warmup` (default 40) ramps the KL term. So early training fits reconstruction +
spatial freely, then the semantic prior engages.

---

## 8. Inspection API (`_model.py`)

- `get_loadings()` → `DataFrame` genes × factors. Columns from `_factor_columns`:
  `shared_0..shared_{L-1}`, then `<cell_type>_0..` per type block, in registry label order.
- `get_latent_expansion()` → per-cell `z_eff` (`n_obs × n_latent*(1+T)`), columns aligned 1:1
  with `get_loadings()`. Lets you read each cell's intensity on each (shared/type) factor.
- `predict_neighborhood()` → α̂ (inherited from SCVIVA). `predict_niche_activation()` → η̂.

---

## 9. Required AnnData layout

counts in `X` (and `layers["counts"]`); `obs["cell_type"]` (labels); `obs["sample"]` (spatial
slide/donor — kNN is computed within sample); `obsm["spatial"]` (2D coords). Optional
`batch_key`. `semantic_map` is a `(n_genes, d)` gene-embedding tensor (rows aligned to
`var_names`), required.

---

## 10. Key defaults / gotchas

- Model defaults: `gate_mode="hard"`, `semisupervised=False`, `gene_likelihood="nb"`,
  `n_latent=10`, `coherence_weight=10.0`, `loss_mode="geometric"`, `decorrelation_loss_weight=120`.
- `semantic_map` is required, registered as a buffer (moves with device).
- Run **Stage-1 setup on a `.copy()`** of adata (UUID isolation) and pass it as
  `semantic_scvi_adata` so cell order matches (guarded).
- Compute is heavy → GPU kernel only; never execute notebooks/training on CPU here.

---

## 11. Minimal usage

```python
# Stage 1
stage1 = scvi.model.SemanticSCVI(adata_s1, semantic_map=semantic_map,
                                 loss_mode="geometric", coherence_weight=10.0)
stage1.train(max_epochs=200, warmup_epochs=20)
adata.obsm["X_scVI"] = stage1.get_latent_representation(adata_s1)

# Stage 2
SemanticSCVIVA.preprocessing_anndata(adata, sample_key="sample", labels_key="cell_type")
SemanticSCVIVA.setup_anndata(adata, labels_key="cell_type", sample_key="sample")
model = SemanticSCVIVA.from_semantic_scvi(stage1, adata, semantic_map=semantic_map,
                                          gate_mode="hard")
model.train(max_epochs=200, warmup_epochs=20)

model.get_loadings()             # genes × (shared + per-type) factors
model.get_latent_expansion()     # per-cell z_eff
model.predict_neighborhood()     # α̂
model.predict_niche_activation() # η̂
```
