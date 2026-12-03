# V3 — single-cell-type SemanticSCVIVA ("ST")

Started 2026-12-02. Regular scVIVA restricted to ONE cell type, with a semantic linear expression decoder.
Replaces the multi-type designs (B1, v2 `V8e_sw100`) for monocyte work.

## Design
- **Stage 1**: plain `scvi.model.SCVI` on all cell types (batch = sample) → `obsm["X_scVI"]`. Used only to build targets.
- **Targets on all cells**: α = neighbour-type fractions over k=20 spatial neighbours (same sample); η = mean
  stage-1 latent of the type-t neighbours. `build_st_targets` (fork `_model_st.py`), categorical type order.
- **Stage 2**: classical monocytes only. `SemanticSCVIVAst(SCVIVA)` / `SemanticNicheVAEst(nicheVAE)`:
  upstream encoder, upstream `NicheDecoder` (η) + `DirichletDecoder` (α) + their loss terms, `n_labels` = all
  neighbour types. Only the expression decoder is swapped (`decoder_kind`).
- Twins: pre-spatial (`spatial_weight=0`, 200 epochs) → post-spatial warm-started from it (`spatial_weight=10`, 40 epochs).
- No gate, type blocks, admixture, foreign mask.
- Spillover: resolVI-corrected counts (user decision). `<dataset>` = resolVI counts, `<dataset>_raw` = raw counts
  (same pipeline; kept as the control for what resolVI changes).

## Decoder arms (K=10, 3 seeds, pre + post) — `notebooks/v3/st_lib.py:ARMS`
| Arm | Decoder |
|---|---|
| A1 | additive, Geneformer whitened to 64 dims, residual ±1, k-means init, decor 20 (`v2_final`) |
| A2 | additive, abtt map, residual ±3, NMF-residual init, decor 200 (v2 spatial recipe) |
| A3 | structural log-linear (semantic_v3 style), raw map, fixed s=15, full KL |
| A4 | A1 on a row-shuffled map |
| A5 | additive, free gene logits (no embedding) |
| A7 | plain scVIVA (MLP decoder), same cells |

## Metrics (fixed 2026-12-02, before any result) — `notebooks/v3/bench_single_type.py`
Primary (biology): blinded LLM judge (pinned `claude-sonnet-5-5`, 3 repeats); hit rate of top-30 specificity genes
(BH q<0.05) on Hallmark / immune / monocyte / BM libraries; distinct Hallmark sets; top-gene expression support;
effective genes; redundancy; seed stability; embedding gap A1 − A4.
Spatial: program ↔ observed-α Spearman within sample; a (program, neighbour type) pair is coupled if median |ρ| ≥ 0.10
with the same sign in ≥ 80 % of samples (≥ 5 samples); post − pre change; pre→post program cosine.
Guards: foreign-marker share of top genes / program mass; η²(sample) of activities ≤ 0.05 wanted; val NB NLL;
val α / η NLL vs A7.
Pick: best judge + hit rate among arms passing guards with gap > 0; tie → sparser.

## Datasets
- **human_bm**: GSE299207 (Yip et al., Blood 2025) full 5K cohort — 21 trephines (4 Ctrl, 2 MGUS, 5 SM, 10 MM),
  910,787 cells × 5,001 genes (`Data/mm_xenium_all21.h5ad`, `notebooks/v3/build_human_bm.py`). Labels: the 10
  previously annotated samples + kNN transfer in the stage-1 latent. Classical monocytes = Leiden clusters of
  `Myeloid` scoring classical > other markers (`prep/mono_subsplit.csv`).
- **mouse_bm**: BCMA Xenium 5K, `Monocyte` → classical sub-split: 17,523 cells × 4,891 genes, 5 samples.

## Log
- 2026-12-02 — model code + smoke (6 arms, save/load, heads identical to upstream) passed. Human cohort built.
- 2026-12-02 — decoder benchmark, K=10, 3 seeds, post-spatial. **Pick: A2** (additive, abtt map, residual ±3, NMF-residual init, decor 200).

  | dataset | cells | judge A1 / A2 / A3 / A4 / A5 | A2 hit hallmark / immune / monocyte / BM | A2 seed stab. | val NLL x: A2 / A7 |
  |---|---|---|---|---|---|
  | human_bm_raw | 40,218 | 4.23 / 6.42 / 5.19 / 2.51 / 1.52 | 0.63 / 0.80 / 0.67 / 0.77 | 0.88 | 597.4 / 594.9 |
  | human_bm (resolVI) | 40,218 | 4.04 / 6.81 / 3.67 / 2.61 / 1.59 | 0.67 / 0.83 / 0.77 / 0.67 | 0.79 | 586.9 / 584.5 |
  | mouse_bm (resolVI) | 17,523 | 5.11 / 6.12 / 2.68 / 2.86 / 1.31 | 0.63 / 0.83 / 0.93 / 0.50 | 0.89 | 669.6 / 666.9 |
  | mouse_bm_raw | 17,523 | 4.77 / 6.10 / – / 2.22 / – | 0.73 / 0.70 / 0.87 / 0.57 | 0.90 | 671.2 / 668.5 |

  - Embedding gap (A2/A1 − A4) positive on every metric and dataset. A3: 4–5 dead programs, support 0.13–0.23. A5 near noise.
  - α / η val NLL of all linear arms ≈ A7 (heads not degraded).
  - Guards FAIL: η²(sample) max 0.18–0.53 in every arm incl. A7 (target 0.05). Foreign mass max of A2 0.29–0.38: erythroid / granulocyte / plasma-gene
    programs survive resolVI (resolVI only ~halves foreign genes in monocytes: mouse Slc4a1 ×0.45, human MZB1 ×0.44) and are the strongest
    niche couplings (program ↔ same-type neighbours, ρ 0.5–0.76).
  - Coupled-pair count does not separate arms (A4, A7 as many pairs) → needs the permutation null; not built yet.
  - scRNA agreement (mouse, top-12 sc genes vs top-30 spatial, only 4 sc programs testable on the panel): A2 matches 2–3, A1 1, A4/A5 0
    (`cache/mouse_bm_st/bench/sc_agreement.csv`). Weak test.
  - Human resolVI first run died after training on a result-key bug (`res[summary][site]`), fixed.
  - Not done: cNMF / non-neg LDVAE baselines, notebooks 18/19, plasma-niche / Harreman follow-ups.

## V3.1 — spillover variants, tuning sweep, baselines (2026-12-02/03)
scVIVA itself: no count correction in the model; ProSeg re-segmentation in the tutorial; at DE time a gene is a group's own
only if it is higher in the group than in its other-type spatial neighbours (N1 test). Carried over as:

| Arm | Change on A2 |
|---|---|
| S1 | neighbour-expression admixture, learned ρ (`0.5·sigmoid(w·log1p(foreign counts)+b)`, Beta(1,30)) |
| S2 | local-marker gene mask: genes ≥2× higher (CP10k ≥1) in other-type neighbours cannot be loaded by programs |
| S3 | S1 + S2 |
| S4 | admixture with fixed ρ = own share on masked genes / neighbours' share, clipped to 0.5 (`admixture_mode="fixed"`) |
| S5 | S4 + S2 |
| B1_cnmf / B2_ldvae | cNMF / non-negative LinearSCVI, no spatial (`baselines_single_type.py`) |

Bench additions: spatial-shift null (`n_coupled_null`), held-out-sample ridge probe activity → α (`probe_r2`), per-program
spillover flags (`spill`: n1_top ≥ 0.3 or n1_mass ≥ 0.2; `nbr_track`), `*_clean` metrics over non-flagged programs.
Judge: every arm re-scored together from an empty cache (scores drift ~0.5–0.9 when arms are scored in separate sessions;
old cache kept as `bench/judge_cache_v30.pkl`). Numbers below replace the V3 judge column.

Post-spatial, 3 seeds (sweep rows 1 seed): judge / nbr_track_max / probe R² / val NLL x
| arm | human_bm | human_bm_raw | mouse_bm | mouse_bm_raw |
|---|---|---|---|---|
| A2 | 6.32 / 0.57 / 0.31 / 586.9 | 6.28 / 0.64 / 0.44 / 597.4 | 5.91 / 0.75 / 0.50 / 669.6 | 5.67 / 0.78 / 0.53 / 671.2 |
| S1 | 6.27 / 0.57 / 0.31 / 586.9 | 6.23 / 0.63 / 0.42 / 597.6 | 5.84 / 0.76 / 0.50 / 669.7 | 5.72 / 0.79 / 0.51 / 670.8 |
| S2 | 5.97 / 0.44 / 0.37 / 588.3 | 5.84 / 0.61 / 0.38 / 599.0 | 5.46 / 0.67 / 0.50 / 671.4 | 5.51 / 0.69 / 0.49 / 673.5 |
| S4 | 5.88 / 0.41 / 0.28 / 596.2 | 5.78 / 0.56 / 0.31 / 605.6 | 5.66 / 0.47 / 0.40 / 681.1 | 5.49 / 0.59 / 0.39 / 680.4 |
| S5 | 5.78 / 0.37 / 0.30 / 596.7 | 5.71 / 0.61 / 0.30 / 606.0 | 5.50 / 0.34 / 0.43 / 681.5 | 5.24 / 0.51 / 0.37 / 680.6 |
| B1_cnmf | 6.24 / 0.17 / 0.10 / – | – | 5.63 / 0.28 / 0.16 / – | – |
| B2_ldvae | 3.21 / 0.24 / 0.09 / – | – | 1.84 / 0.21 / 0.05 / – | – |
| A4 (shuffled) | 2.32 | 2.34 | 2.76 | 2.08 |

- S1: learned ρ collapses to ~0 everywhere → identical to A2.
- S2/S3: `n_spill` = 0 by construction, but the erythroid program reforms on unmasked genes (mouse: Epb41, Stom, …; nbr_track 0.64–0.69).
- S4/S5: ρ mean 0.25–0.33 (likely over-attributing; clip at 0.5). Largest drop in neighbour tracking (mouse resolVI 0.75 → 0.34, foreign mass 0.38 → 0.03),
  clean monocyte hit rate up (0.57 → 0.67–0.80), but val NLL +1.5 % (fails the 1 % rule), judge −0.3 to −0.5, probe R² −0.1. Weak on human raw.
- No variant passes all pick criteria. A2 stays default; S5 on resolVI counts is the candidate if ρ is calibrated (scale / lower clip).
- cNMF ≈ A2 on the judge (human 6.24 vs 6.32, mouse 5.63 vs 5.91) and also returns erythroid / plasma / stromal / platelet programs (3 of 10 flagged) →
  contamination is in the counts. A2's margin is niche information (probe R² 0.31–0.50 vs 0.10–0.16), sparsity (eff. genes 26–42 vs 390–470) and redundancy (0.01 vs 0.34).
- Spatial-shift null removes almost no coupled pairs in any arm; excluding flagged programs roughly halves A2's count.
- Tuning sweep (human_bm, seed 0, 18 configs, dirs `A2__<tag>`): judge 5.4–6.6 vs A2 seed-mean 6.32; nothing beats the defaults beyond seed noise.
  K=6: judge 6.56 (clean 7.00) but fewer programs; K=15/20: 5.38 / 4.72. spatial_weight 1 / 10 / 30 / 100 → probe R² 0.14 / 0.31 / 0.43 / 0.43, NLL 588.9 / 586.9* / 598.6 / 604.7
  (*3-seed mean; seed 0 is 594.1). Joint training from scratch: judge 5.50, NLL +4. Defaults kept.
- Not done: STAMP / NSF baselines, k_nn and η-embedding sweeps, 3-seed rerun of sweep configs, scRNA agreement with permutation null, niche-DE cross-check,
  Crohn's SCP3259 metadata check, ProSeg availability, notebooks 18/19.

### S5 ρ calibration on resolVI counts (2026-12-03, 3 seeds, all arms re-judged together; old cache `judge_cache_v31.pkl`)
Uncalibrated S5: median ρ 0.22 human / 0.34 mouse, 13–24 % of cells at the 0.5 clip. Dirs `S5__<tag>`.
judge / nbr_track_max / val NLL x (Δ vs A2) / clean monocyte hit / programs with judge ≥ 6
| arm | human_bm | mouse_bm |
|---|---|---|
| A2 | 6.18 / 0.57 / 586.9 / 0.67 / 5.7 | 5.78 / 0.75 / 669.6 / 0.57 / 3.0 |
| S2 (mask only) | 5.86 / 0.44 / +0.2 % / 0.80 / 4.3 | 5.33 / 0.67 / +0.3 % / 0.80 / 4.0 |
| S5 | 5.67 / 0.37 / +1.7 % / 0.83 / 4.0 | 5.43 / 0.34 / +1.8 % / 0.67 / 4.0 |
| S5 ρ×0.5 (`sc50`) | 5.83 / 0.42 / +0.7 % / 0.77 / 4.3 | 5.62 / 0.54 / +0.7 % / 0.80 / 4.7 |
| S5 ρ×0.25 (`sc25`) | 5.87 / 0.44 / +0.3 % / 0.77 / 4.7 | 5.50 / 0.65 / +0.3 % / 0.80 / 4.3 |
| S5 ρ ≤ 0.2 (`mx20`) | 5.91 / 0.40 / +0.9 % / 0.87 / 4.3 | 5.48 / 0.57 / +0.7 % / 0.80 / 4.3 |
| S5 ratio ≥5× (`r5`) | 6.14 / 0.51 / +1.1 % / 0.67 / 4.0 | 5.62 / 0.76 / 0.0 % / 0.53 / 3.3 |

- Monotone trade-off: less ρ → better fit, more neighbour tracking. No setting keeps the full reduction at A2's fit.
- Stricter foreign set is useless: ≥5× leaves 36 human / 5 mouse genes, ≥10× 2 / 0 (neighbour mean is diluted over all other types) → behaves like A2.
- Human: the mask alone gives most of the reduction (0.57 → 0.44); admixture adds little. Mouse: admixture strength matters (0.67 → 0.54 → 0.34).
- **Pick within the 1 % NLL rule: S5 with ρ×0.5** (`--arm S5 --set rho_scale=0.5`). Judge 0.2–0.35 below A2 (run-to-run judge noise ≈ 0.15).

### Spatial weight on the picked model (2026-12-03, S5 ρ×0.5, 3 seeds, judged together; old cache `judge_cache_v32.pkl`)
| arm | judge h / m | probe R² h / m | val NLL x h / m | nbr_track_max h / m |
|---|---|---|---|---|
| A2 (sw 10) | 6.12 / 5.72 | 0.31 / 0.50 | 586.9 / 669.6 | 0.57 / 0.75 |
| S5 ρ×0.5, sw 10 | 5.81 / 5.47 | 0.34 / 0.41 | 591.0 / 674.1 | 0.42 / 0.54 |
| S5 ρ×0.5, sw 30 (`S5__sc50sw30`) | 5.64 / 5.56 | 0.38 / 0.44 | 594.7 / 676.2 | 0.46 / 0.48 |

sw 30: probe R² only +0.03–0.04 (the +0.12 on A2 seed 0 did not replicate), NLL 1.3 % / 1.0 % above A2, α / η val NLL slightly worse. **Keep 10.**

## FROZEN basic design (2026-12-03, user-accepted)
resolVI counts → stage-1 scVI on all types (targets, k=20) → scVIVA on classical monocytes with the A2 semantic additive decoder, K=10,
local-marker gene mask (≥2×, CP10k ≥1) + fixed-ρ neighbour admixture ×0.5, pre 200 epochs → post 40 epochs at spatial_weight 10.
Run: `train_single_type.py --dataset <ds> --arm S5 --seed <s> --tag sc50 --set rho_scale=0.5` → `cache/<ds>_st/S5__sc50/s<seed>/`.
Known open weakness: η²(sample) of activities up to ~0.2 (all arms incl. plain scVIVA); no per-sample decoder offset tried.

## Spleen Xenium 5K benchmark (2026-12-03)

Dataset search: no public set is at once human Xenium 5K, deep, expert-labelled, multi-donor and open. Chosen: spleen GSE326743
(7 donors, 1.81M cells, 5,093 genes, manual 4-level labels; `notebooks/v3/build_spleen_xe5k.py` → `Data/spleen_xe5k.h5ad`).
Rejected: CosMx NSCLC (user: Xenium only), breast 5K atlas (label transfer), kidney AIN Zenodo 21793755 (10k macrophages, disease
biopsies median 46–169 transcripts), lung fibrosis / hypothalamus (≤366 genes), Visium HD (no per-cell labels).

Target: red pulp macrophages (201,046; median 84 transcripts). Modelled cells: ≥100 raw transcripts (86,932), sampled evenly over
donors → 57,150 × 4,972 genes. K=10, 3 seeds, all arms judged in one session.

| counts | arm | judge | judge clean | n_spill | nbr_track_max | probe R² | η²(sample) | NLL |
|---|---|---|---|---|---|---|---|---|
| raw | A2 | 5.24 | 5.33 | 3.0 | 0.67 | 0.22 | 0.21 | 557.9 |
| raw | S5 ρ×0.5 (frozen) | 4.71 | 4.71 | 0 | 0.56 | 0.21 | 0.22 | 562.7 |
| raw | A4 shuffled | 2.22 | 1.98 | 3.3 | 0.36 | 0.24 | 0.19 | 564.3 |
| raw | A5 free linear | 2.54 | 1.69 | 2.7 | 0.61 | 0.15 | 0.18 | 563.6 |
| raw | A7 scVIVA | – | – | – | – | 0.35 | 0.33 | 555.9 |
| raw | cNMF | 5.49 | 5.52 | 3.7 | 0.28 | 0.05 | 0.61 | – |
| raw | LDVAE | 2.93 | 2.65 | 2.7 | 0.22 | 0.03 | 0.18 | – |
| resolVI | A2 | 5.27 | 5.21 | 2.7 | 0.61 | 0.21 | 0.29 | 554.1 |
| resolVI | S5 ρ×0.5 (frozen) | 4.79 | 4.79 | 0 | 0.49 | 0.22 | 0.31 | 559.6 |
| resolVI | A4 shuffled | 2.42 | 2.34 | 2.7 | 0.38 | 0.20 | 0.18 | 560.5 |
| resolVI | A5 free linear | 2.29 | 1.76 | 1.7 | 0.61 | 0.13 | 0.17 | 559.8 |
| resolVI | A7 scVIVA | – | – | – | – | 0.33 | 0.30 | 552.5 |
| resolVI | cNMF | 5.07 | 4.94 | 3.0 | 0.25 | 0.04 | 0.67 | – |
| resolVI | LDVAE | 3.00 | 2.49 | 3.0 | 0.17 | 0.03 | 0.16 | – |

Findings: semantic decoder ≫ shuffled / free linear (5.2 vs 2.2–2.5), as on BM. cNMF ≈ A2 on judge but probe R² 0.04–0.05 and
η²(sample) 0.6+. S5 removes flagged spillover programs, costs ~0.5 judge and ~1% NLL; nbr tracking stays 0.49–0.56. resolVI changes
little (nnz 0.023 vs 0.022 raw). Absolute judge lower than BM (A2 6.2). n_coupled_null not discriminating (shuffled ≈ A2).
hit_* columns use monocyte/BM gene sets — not valid for spleen macrophages.

## Repo clean-up (2026-12-04)

Single-type model is the current SemanticSCVIVA. V1 (two-stage structured latent) model code, the V1/V2 notebooks, scripts,
docs, results and caches, and the CosMx / breast / kidney leftovers were moved to `../_archive/SemanticSCVIVA_pre_v3/`.
Fork keeps `_model_v2.py` / `_module_v2.py` (shared decoder + init helpers; single-cell arm of the SemanticSCVI benchmark).
Wrapper is now `notebooks/v3/_run_py.sh`.
