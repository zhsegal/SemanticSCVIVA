# SemanticSCVIVA

**scVIVA on one cell type with a semantic linear program decoder.** Niche targets come from all cell types; the model
itself sees one type and learns K interpretable, non-negative gene programs read off a gene-embedding map, next to
scVIVA's unchanged niche heads.

- **Model code lives in the fork**, not here: `scvi-tools-neural-nmf/src/scvi/external/semantic_scviva/`
  (`_model_st.py: SemanticSCVIVAst`, `_module_st.py: SemanticNicheVAEst`; `_model_v2.py` / `_module_v2.py` hold the
  shared decoder and init helpers and the single-cell arm used by the SemanticSCVI benchmark). This repo is
  **analysis only**.
- Design, arms, results: `docs/V3_TRACKING.md`.
- Progress: log significant changes to Notion per the protocol in root `../.claude/CLAUDE.md`
  → this project's page id is `38b57932-739c-816e-b1f1-c1104f7b7814`.
  Fork-side edits under `src/scvi/external/semantic_scviva/` belong to **this** project — log them here.
- Everything before the single-type model (V1 two-stage structured-latent model, V2, their notebooks, caches) is in
  `../_archive/SemanticSCVIVA_pre_v3/` (untracked).

## Frozen design (2026-12-03)

1. resolVI-corrected counts (optional; raw counts work).
2. Stage 1: scVI on **all** cell types → α (composition) and η (niche activation) targets, k = 20 neighbours.
3. Stage 2: scVIVA on **one** cell type. Expression decoder = additive non-negative programs on the Geneformer map
   (arm `A2`: abtt embedding, residual ±3, NMF-residual init, decorrelation 200), K = 10. scVIVA `NicheDecoder` +
   `DirichletDecoder` unchanged.
4. Spillover: local-marker gene mask (≥2× in other-type neighbours, CP10k ≥ 1) + fixed-ρ neighbour admixture × 0.5
   (arm `S5`, `rho_scale=0.5`).
5. Training: 200 epochs without the spatial loss → 40 epochs with `spatial_weight=10`.

Open weakness: programs carry a donor/sample effect (η² ≈ 0.2–0.3).

## Pipeline (`notebooks/v3/`)

```
prep_single_type.py   --dataset <ds> --step {resolvi|prep|nbr} [--counts raw]   # cache/<ds>[_raw]_st/prep
train_single_type.py  --dataset <ds> --arm S5 --seed 0 --tag sc50 --set rho_scale=0.5
baselines_single_type.py --dataset <ds> --method {cnmf|ldvae} --seed 0
bench_single_type.py  --dataset <ds>            # cache/<ds>_st/bench/summary.csv
judge_single_type.py  --dataset <ds> --stage post
```

- `st_lib.py` — arms (`A1`–`A7` decoder ablations, `S1`–`S5` spillover variants), fitting, caching.
- Datasets (`prep_single_type.py: DATASETS`): `human_bm` (Xenium 5K, classical monocytes), `mouse_bm`, `spleen`
  (Xenium Prime 5K, red pulp macrophages). Builders: `build_human_bm.py`, `build_spleen_xe5k.py`,
  `../build_mm_xenium.py`, `../build_mouse_xenium.py`.
- LSF launchers: `jobs_st_train.sh`, `jobs_st_sweep.sh`, `jobs_st_baseline.sh`; generic wrapper `_run_py.sh`.
- Judge: score all arms of a dataset in **one** session with a fresh `bench/judge_cache.pkl` — scores drift between
  sessions.

## Required AnnData layout

Counts in `layers["counts"]`, `obs["cell_type"]`, `obs["sample"]` (slide/donor), `obsm["spatial"]`; a gene-embedding
map `{"map": tensor[G, D], "genes": [...]}`.

## Execution

- Conda env `neural_nmf_env` (editable `scvi-tools-neural-nmf` fork). Training runs on WEXAC GPU via bsub
  (`gsla_high_gpu -n 1`), CPU steps on `short`; see memory `wexac-queue-guide`.
- ⚠️ **Login node is fragile.** No training, no big recursive find/rg, no huge reads there.

## Git

- Repo: `git@github.com:zhsegal/SemanticSCVIVA.git`, branch `main`. Commit via
  `bash ../scripts/gitsave.sh "<msg>" <files...>` (explicit paths only; never `-A`).
