"""Analysis helpers for the SemanticSCVIVA notebooks (02, 03, 04).

Thin wrappers over ``benchmark_modalities`` (imported as ``bm``) — model code lives in the
fork, this repo is analysis only. Three groups:

  * plots     — ``plot_loadings_heatmap``, ``plot_spatial_factor_intensities``.
  * enrichment— per-block MSigDB enrichment (shared block → Hallmark; each per-cell-type block
                → its own C2/C7) reported per cell type and pooled, plus the leaderboard.
  * niche     — factor ↔ niche coupling: ρ(z, α) and ρ(z, η) against both the model's
                predictions and the observed k-NN targets, with a fov-block permutation null,
                per-cell-type masking of η's structural zeros, and the factor cards that read
                a factor out as "genes … / niche partner … / partner's program …", plus
                ``niche_label_agreement`` for datasets that ship niche/spatial-domain labels.

Requires the fork notebooks dir on ``sys.path`` (for ``benchmark_modalities``).
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

import benchmark_modalities as bm

MODEL_ORDER = ["pre_spatial", "post_spatial"]   # pins hue order + tab10 colors everywhere


# --------------------------------------------------------------------------- #
# Block slicers (factor columns are ``shared_*`` then ``<cell_type>_*``)
# --------------------------------------------------------------------------- #
def shared_block(df):
    """Columns of the shared (type-agnostic) block."""
    return df[[c for c in df.columns if c.startswith("shared_")]]


def type_block(df, cell_type):
    """Columns of one cell type's block."""
    return df[[c for c in df.columns if c.startswith(f"{cell_type}_")]]


# --------------------------------------------------------------------------- #
# §5 (a) — per-factor gene loadings heatmap, before vs after
# --------------------------------------------------------------------------- #
def plot_loadings_heatmap(before, after, figsize=(16, 9)):
    """Block-diagonal staircase heatmap of genes × factors, before vs after.

    Genes are grouped by the factor BLOCK they load highest in (shared first, then each
    cell-type block in column order) and sorted within group by peak loading. Shared
    0–p99 color scale and gene order on both panels; block gridlines drawn.
    """
    assert list(before.columns) == list(after.columns)
    assert list(before.index) == list(after.index)

    cols = list(after.columns)
    col_block = [c.rsplit("_", 1)[0] for c in cols]
    block_names = list(dict.fromkeys(col_block))                 # unique, in column order
    col_block_id = np.array([block_names.index(b) for b in col_block])

    A = after.to_numpy()
    gene_topcol = A.argmax(1)
    gene_peak = A.max(1)
    order_idx = np.lexsort((-gene_peak, gene_topcol))
    gene_order = after.index[order_idx]

    gene_block_id = col_block_id[gene_topcol][order_idx]
    row_bounds = np.flatnonzero(np.diff(gene_block_id)) + 1
    col_bounds = np.flatnonzero(np.diff(col_block_id)) + 1
    edges = np.concatenate(([0], row_bounds, [len(gene_order)]))
    grp_centers = (edges[:-1] + edges[1:]) / 2
    grp_labels = [block_names[gene_block_id[int(c)]] for c in (edges[:-1] + edges[1:]) // 2]

    vmax = float(np.percentile(np.concatenate([before.to_numpy().ravel(), A.ravel()]), 99))

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, df, title in [
        (axes[0], before, "before (SemanticSCVIVA, spatial off)"),
        (axes[1], after, "after (SemanticSCVIVA)"),
    ]:
        sns.heatmap(
            df.loc[gene_order], cmap="viridis", ax=ax, vmin=0, vmax=vmax,
            yticklabels=False, xticklabels=True, cbar=True, cbar_kws=dict(fraction=0.046),
        )
        for b in row_bounds:
            ax.axhline(b, color="w", lw=0.6, ls="--")
        for b in col_bounds:
            ax.axvline(b, color="w", lw=0.8)
        ax.set_title(title); ax.set_xlabel("factor")
        ax.set_ylabel("gene (grouped by top factor block)")
        ax.tick_params(axis="x", labelsize=5)
    axes[0].set_yticks(grp_centers)
    axes[0].set_yticklabels(grp_labels, fontsize=7, rotation=0)
    fig.suptitle("Per-factor gene loadings — genes clustered by cell-type block", y=1.0)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# §5 (b) — spatial factor intensities on one slide, before vs after
# --------------------------------------------------------------------------- #
def plot_spatial_factor_intensities(adata, before_exp, after_exp, block="shared", slide=None):
    """Grid of before/after spatial scatters for one block's factors on a single slide.

    ``before_exp`` / ``after_exp`` are ``model.get_latent_expansion()`` DataFrames; columns
    are filtered to the requested ``block``. ``slide`` defaults to the first ``obs['sample']``.
    """
    if slide is None:
        slide = adata.obs["sample"].unique()[0]
    print("slides:", list(adata.obs["sample"].unique()), "| using:", slide)
    mask = (adata.obs["sample"] == slide).to_numpy()
    xy = adata.obsm["spatial"][mask]

    before = before_exp.filter(like=f"{block}_").to_numpy()[mask]
    after = after_exp.filter(like=f"{block}_").to_numpy()[mask]
    n_factors = before.shape[1]

    fig, axes = plt.subplots(n_factors, 2, figsize=(8, 2.2 * n_factors), squeeze=False)
    for i in range(n_factors):
        for j, (M, name) in enumerate(
            [(before, "before (spatial off)"), (after, "after (SemanticSCVIVA)")]
        ):
            ax = axes[i, j]
            sct = ax.scatter(xy[:, 0], xy[:, 1], c=M[:, i], s=2, cmap="viridis")
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.invert_yaxis()  # Xenium spatial y grows downward (image convention)
            ax.set_title(f"{block} factor {i} — {name}", fontsize=8)
            fig.colorbar(sct, ax=ax, fraction=0.046)
    fig.suptitle(f"Spatial factor intensity reshaped by the spatial model (slide {slide})", y=1.0)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# §6 — per-block MSigDB enrichment
# --------------------------------------------------------------------------- #
def safe_type(cell_type):
    """Filesystem-safe cell-type token used in ``type_<safe>_c{2,7}.gmt`` names."""
    return re.sub(r"[^0-9A-Za-z]+", "_", cell_type).strip("_")


def build_block_libraries(fork_nb, cell_types, lib1_name="lib1_immune.gmt"):
    """Map each factor block to its own gene-set libraries.

    ``{"shared": {"H": <Hallmark>},
       "<cell_type>": {"<LABEL>": <sets>, ...}, ...}``

    Hallmark is split out of ``lib1_immune.gmt``; each cell type's libraries are whatever
    ``type_<safe>_<LABEL>.gmt`` files ``_build_type_libs.py`` produced (LABEL derived from the
    filename, e.g. C8/CP/CGP/C7). Empty/missing files are warned and skipped.
    """
    fork_nb = Path(fork_nb)
    libs = {"shared": {"H": bm.load_libraries(str(fork_nb / lib1_name), None)["H"]}}
    for ct in cell_types:
        safe = safe_type(ct)
        prefix = f"type_{safe}_"
        d = {}
        for p in sorted(fork_nb.glob(f"{prefix}*.gmt")):
            label = p.stem[len(prefix):]
            gs = bm._load_gmt(str(p))
            if gs:
                d[label] = gs
            else:
                print(f"  [warn] {p.name} empty for {ct} ({label}) — skipping")
        if not d:
            print(f"  [warn] no {prefix}*.gmt for {ct} — run _build_type_libs.py")
        libs[ct] = d
    return libs


def block_enrichment(loadings, block_libraries, adata,
                     gene_mapping=("feature_name", "feature_name"), n_top=30):
    """Raw per-block hypergeometric detail (uncorrected).

    One row per (Model, Block, Library, Factor, gene_set): the shared block's factors are
    tested against its H; each ``<ct>_*`` block against that type's C2/C7. Reuses
    ``bm.symbol_map`` (universe = panel genes) and ``bm._hg_rows``. BH correction is applied
    later in :func:`summarize_block_enrichment`, per aggregation set.
    """
    idmap, universe = bm.symbol_map(adata, gene_mapping)
    rows = []
    for model, L in loadings.items():
        for block, blibs in block_libraries.items():
            cols = [c for c in L.columns if c.startswith(f"{block}_")]
            if not cols:
                continue
            cell_type = None if block == "shared" else block
            for lib_label, library in blibs.items():
                for f in cols:
                    top = L[f].nlargest(n_top).index.tolist()
                    genes = set(idmap.get(g, g) for g in top)
                    for r in bm._hg_rows(genes, library, universe):
                        rows.append(dict(
                            Model=model, Block=block, CellType=cell_type,
                            Library=lib_label, Factor=str(f), gene_set=r["gene_set"],
                            overlap=r["overlap"], set_size=r["set_size"],
                            ER=r["ER"], pvalue=r["pvalue"],
                        ))
    return pd.DataFrame(rows)


def _best_per_factor(sub, q_thresh, er_thresh):
    """BH-correct one correction set, then keep each factor's best (smallest-p) program."""
    sub = sub.reset_index(drop=True)
    sub = sub.assign(qvalue=multipletests(sub["pvalue"].to_numpy(), method="fdr_bh")[1])
    best = sub.loc[sub.groupby(["Block", "Factor"])["pvalue"].idxmin()].copy()
    best["significant"] = best["qvalue"] < q_thresh
    best["sig_strong"] = best["significant"] & (best["ER"] > er_thresh)
    return best


def _agg(best):
    return pd.Series({
        "n_factors": best["Factor"].nunique(),
        "prop_sig": best["significant"].mean(),
        "prop_sig_strong": best["sig_strong"].mean(),
        "median_ER": best["ER"].median(),
        "median_ER_sig": best.loc[best["significant"], "ER"].median(),
    })


def summarize_block_enrichment(detail, q_thresh=0.05, er_thresh=2.0):
    """(per_type, pooled) enrichment summaries from :func:`block_enrichment` detail.

    BH is applied **within each aggregation set separately**:
      * ``per_type`` — one row per (Model, Block, Library); best program per factor, then
        graded metrics (``median_ER``, ``median_ER_sig``, ``prop_sig``...).
      * ``pooled``   — shared/H kept as-is; all per-cell-type blocks pooled per (Model, Library)
        (BH across every type-block factor×geneset test) → ``Block == "all_types"``.
    """
    per_rows = []
    for (model, block, lib), sub in detail.groupby(["Model", "Block", "Library"]):
        r = _agg(_best_per_factor(sub, q_thresh, er_thresh))
        r["Model"], r["Block"], r["Library"] = model, block, lib
        r["CellType"] = None if block == "shared" else block
        per_rows.append(r)
    per_type = pd.DataFrame(per_rows)

    pooled_rows = []
    shared = detail[detail["Block"] == "shared"]
    for (model, lib), sub in shared.groupby(["Model", "Library"]):
        r = _agg(_best_per_factor(sub, q_thresh, er_thresh))
        r["Model"], r["Block"], r["Library"] = model, "shared", lib
        pooled_rows.append(r)
    types = detail[detail["Block"] != "shared"]
    for (model, lib), sub in types.groupby(["Model", "Library"]):
        r = _agg(_best_per_factor(sub, q_thresh, er_thresh))
        r["Model"], r["Block"], r["Library"] = model, "all_types", lib
        pooled_rows.append(r)
    pooled = pd.DataFrame(pooled_rows)
    return per_type, pooled


def _barplot(ax, data, x, metric, hue, title, hue_order=None, palette=None):
    if data.empty:
        ax.set_axis_off()
        ax.set_title(f"{title}\n(no gene sets)", fontsize=9)
        return
    sns.barplot(data=data, x=x, y=metric, hue=hue, hue_order=hue_order, palette=palette, ax=ax)
    ax.set_title(title, fontsize=10); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30, labelsize=8)


def plot_block_enrichment(per_type, pooled, metric="median_ER", panel_w=4.5, height=4,
                          model_order=None):
    """Panels: shared→H, one per distinct per-cell-type library label, and pooled (all libraries).

    ``model_order`` pins the hue order + colors (tab10, first→blue) so the pre/post twins match
    the other benchmark plots; defaults to pre_spatial-then-post_spatial. One shared legend.
    """
    present = list(per_type["Model"].unique())
    if model_order is None:
        model_order = [m for m in ("pre_spatial", "post_spatial") if m in present] or present
    palette = dict(zip(model_order, sns.color_palette("tab10", len(model_order))))
    nonshared = per_type[per_type["Block"] != "shared"]
    labels = sorted(nonshared["Library"].unique())
    n = 2 + len(labels)
    fig, axes = plt.subplots(1, n, figsize=(panel_w * n, height), squeeze=False)
    axes = axes[0]
    _barplot(axes[0], per_type[per_type["Block"] == "shared"], "Library", metric, "Model",
             "shared block → H", model_order, palette)
    for ax, lib in zip(axes[1:1 + len(labels)], labels):
        _barplot(ax, nonshared[nonshared["Library"] == lib], "CellType", metric, "Model",
                 f"per cell type → {lib}", model_order, palette)
    _barplot(axes[-1], pooled, "Library", metric, "Model", "pooled (shared + all types)",
             model_order, palette)
    for ax in axes:                       # drop per-panel legends -> single figure legend
        if ax.get_legend():
            ax.get_legend().remove()
    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[m]) for m in model_order]
    fig.legend(handles, model_order, loc="upper right", fontsize=8, title="Model")
    fig.suptitle(f"MSigDB per-block enrichment — {metric}", y=1.04)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Leaderboard
# --------------------------------------------------------------------------- #
def build_leaderboard(model_names, sparsity_summary, collin_summary, per_type, pooled,
                      meta_summary, niche_summary=None):
    """One row per twin across all modalities, incl. shared-H and pooled-type enrichment.

    ``niche_summary`` (from :func:`niche_coupling_summary`) appends the α/η coupling columns.
    ``frac_used`` is deliberately absent — it is 1.0 for every twin on a 313-gene panel.
    """
    lb = pd.DataFrame({"Model": model_names}).set_index("Model")
    spm = sparsity_summary.set_index("Model")
    lb["sparsity_gini_support"] = spm["gini_support"]
    lb["mean_abs_collin"] = collin_summary.set_index("Model")["mean_abs_offdiag"]
    sh = per_type[per_type["Block"] == "shared"].set_index("Model")
    lb["bestprog_shared_H_medianER"] = sh["median_ER_sig"]
    pt = pooled[pooled["Block"] == "all_types"]
    lb["bestprog_pooled_medianER"] = pt.groupby("Model")["median_ER_sig"].max()
    lb["meta_bio_minus_batch"] = meta_summary.set_index("Model")["bio_minus_batch"]
    if niche_summary is not None:
        ns = niche_summary.set_index("Model")
        for c in ns.columns:
            lb[c] = ns[c]
    return lb.reset_index()


# --------------------------------------------------------------------------- #
# Factor ↔ niche coupling — the three coordinate systems
#
#   z      (N, K)         shared latent; the ONLY thing the α/η decoders consume
#   z_eff  (N, K*(1+T))   gated structured latent; genes via ``model.get_loadings()``
#   α      (N, T)         niche composition — who is in my k-NN niche
#   η      (N, T, K1)     neighbour cell state — axis 2 is the STAGE-1 SemanticSCVI latent,
#                         itself a linear gene basis via ``stage1.get_loadings()``
#
# Both spatial decoders are 1-hidden-layer MLPs, so Spearman is primary and Pearson is a
# secondary column. α̂/η̂ are functions of z, so ρ(z, α̂) is a decoder readout, not evidence —
# every correlation is therefore also computed against the observed k-NN targets in
# ``adata.obsm["niche_composition"]`` / ``["niche_activation"]``.
# --------------------------------------------------------------------------- #
def _factor_blocks(model):
    """``(['shared', <ct>, ...], n_latent)`` from the loadings column names."""
    cols = list(model.get_loadings().columns)
    blocks = list(dict.fromkeys(c.rsplit("_", 1)[0] for c in cols))
    return blocks, len(cols) // len(blocks)


def get_niche_frames(model, adata=None, labels_key="cell_type",
                     niche_composition_key="niche_composition",
                     niche_activation_key="niche_activation", check=True):
    """Every coordinate system on one aligned cell-type axis.

    Returns ``dict`` with

      ``z``          (N, K) DataFrame, columns ``shared_i`` (matches the loadings' shared block)
      ``z_eff``      (N, K*(1+T)) DataFrame from ``model.get_latent_expansion()``
      ``alpha_pred`` / ``alpha_obs``  (N, T) DataFrames, columns = cell types
      ``eta_pred``   / ``eta_obs``    (N, T*K1) DataFrames, MultiIndex columns (cell_type, ``Z1_k``)
      ``cell_types`` block order, ``n_latent``, ``n_z1``

    The three cell-type axes are ordered differently upstream — factor blocks follow the labels
    registry (alphabetical), while both obsm targets follow ``obs[labels_key].unique()`` (order of
    first appearance). Everything is reindexed onto the block order here so no downstream code has
    to think about it.
    """
    adata = model.adata if adata is None else adata
    blocks, n_latent = _factor_blocks(model)
    cell_types = blocks[1:]

    obs_order = adata.obs[labels_key].unique().tolist()      # α/η axis-1 order
    take = [obs_order.index(ct) for ct in cell_types]

    alpha_obs = pd.DataFrame(np.asarray(adata.obsm[niche_composition_key]),
                             index=adata.obs_names, columns=obs_order)[cell_types]
    alpha_pred = pd.DataFrame(model.predict_neighborhood(adata),
                              index=adata.obs_names, columns=obs_order)[cell_types]

    eta_obs_3d = np.asarray(adata.obsm[niche_activation_key])[:, take, :]
    eta_pred_3d = model.predict_niche_activation(adata)[:, take, :]
    n_z1 = eta_obs_3d.shape[2]
    eta_cols = pd.MultiIndex.from_product([cell_types, [f"Z1_{k}" for k in range(n_z1)]],
                                          names=["cell_type", "z1"])
    to_df = lambda M: pd.DataFrame(M.reshape(len(adata), -1), index=adata.obs_names,
                                   columns=eta_cols)

    z = pd.DataFrame(model.get_latent_representation(adata), index=adata.obs_names,
                     columns=[f"shared_{i}" for i in range(n_latent)])
    frames = dict(z=z, z_eff=model.get_latent_expansion(adata),
                  alpha_pred=alpha_pred, alpha_obs=alpha_obs,
                  eta_pred=to_df(eta_pred_3d), eta_obs=to_df(eta_obs_3d),
                  cell_types=cell_types, n_latent=n_latent, n_z1=n_z1)
    if check:
        _check_frames(frames, eta_obs_3d)
    return frames


def _check_frames(frames, eta_obs_3d):
    """α rows sum to 1; η_obs is zero exactly where α_obs is (its structural-zero pattern)."""
    for k in ("alpha_pred", "alpha_obs"):
        s = frames[k].to_numpy().sum(1)
        assert np.allclose(s, 1.0, atol=1e-3), f"{k} rows do not sum to 1 (max dev {abs(s-1).max():.2g})"
    eta_zero = np.abs(eta_obs_3d).sum(-1) == 0
    agree = float((eta_zero == (frames["alpha_obs"].to_numpy() == 0)).mean())
    assert agree > 0.99, f"eta_obs zero-pattern matches alpha_obs only {agree:.1%} — axes misaligned?"
    print(f"  checks ok | eta/alpha zero-pattern agreement {agree:.3%} | "
          f"{frames['alpha_obs'].shape[1]} cell types: {frames['cell_types']}")


# --------------------------------------------------------------------------- #
# Vectorised correlation (all pairs at once; matmul on standardised columns)
# --------------------------------------------------------------------------- #
def _standardize(M):
    M = np.asarray(M, dtype=np.float64)
    M = M - M.mean(0, keepdims=True)
    sd = M.std(0, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, M / sd, np.nan)


def corr_matrix(A, B, method="spearman"):
    """All-pairs correlation of two column sets -> DataFrame ``A.columns × B.columns``.

    Spearman = Pearson on column ranks. Constant columns come back as NaN, not 0.
    """
    a, b = np.asarray(A, float), np.asarray(B, float)
    if method == "spearman":
        a, b = rankdata(a, axis=0), rankdata(b, axis=0)
    R = _standardize(a).T @ _standardize(b) / len(a)
    idx = A.columns if hasattr(A, "columns") else range(R.shape[0])
    cols = B.columns if hasattr(B, "columns") else range(R.shape[1])
    return pd.DataFrame(R, index=idx, columns=cols)


def fov_permutation_null(A, B, groups, n_perm=50, method="spearman", seed=0):
    """Null for ``max |ρ|`` under a **block-circular shift** of ``B`` between whole fovs.

    Cells are spatially autocorrelated, so at N≈10⁵ every naive p-value is ~0 and useless. Rows
    are sorted by ``groups`` (fov) and ``B`` is rolled by a random fov boundary, which keeps each
    fov's internal structure but destroys the cell-to-niche pairing.

    Returns ``(null_max_dist, rho95)``.
    """
    a, b = np.asarray(A, float), np.asarray(B, float)
    if method == "spearman":
        a, b = rankdata(a, axis=0), rankdata(b, axis=0)
    order = np.argsort(np.asarray(groups).astype(str), kind="stable")
    a, b = _standardize(a[order]), _standardize(b[order])
    g = np.asarray(groups).astype(str)[order]
    bounds = np.flatnonzero(g[1:] != g[:-1]) + 1
    if len(bounds) < 2:
        return np.array([]), np.nan
    rng = np.random.default_rng(seed)
    n = len(a)
    null = [np.nanmax(np.abs(a.T @ np.roll(b, s, axis=0) / n))
            for s in rng.choice(bounds, size=min(n_perm, len(bounds)), replace=False)]
    return np.array(null), float(np.percentile(null, 95))


def _within_group_corr(A, B, groups, method="spearman", min_cells=50):
    """Mean of the per-group correlation matrices — the Simpson's-paradox control."""
    g = np.asarray(groups).astype(str)
    mats = [corr_matrix(A[m], B[m], method) for m in (g == u for u in np.unique(g))
            if m.sum() >= min_cells]
    return sum(mats) / len(mats) if mats else corr_matrix(A, B, method) * np.nan


# --------------------------------------------------------------------------- #
# The coupling table
# --------------------------------------------------------------------------- #
def _flat(R, col_name, value_name):
    """Correlation matrix -> long ``Factor, <col_name>, <value_name>``."""
    return (R.rename_axis(index="Factor", columns=col_name).reset_index()
             .melt(id_vars="Factor", var_name=col_name, value_name=value_name))


def z_niche_coupling(frames, factors="z", fov=None, within=None, n_perm=50, min_cells=200):
    """Tidy ρ table: every factor × every niche coordinate, prediction and observation.

    One row per (Model, Target ∈ {alpha, eta}, Kind ∈ {pred, obs}, Factor, CellType, Z1dim) with
    ``rho`` (Spearman), ``rho_pearson``, ``rho_within`` (mean of per-``within``-group ρ),
    ``rho_null95`` and ``passes_null``.

    ``frames`` is ``{model_name: get_niche_frames(...)}``. ``factors`` picks the factor axis:
    ``"z"`` (default, the 10 shared dims — exactly what the α/η decoders see) or a column subset
    of ``z_eff``. η is masked per cell type to cells that actually **have** a type-t neighbour
    (``alpha_obs[:, t] > 0``); without that mask η's structural zeros manufacture the correlation.
    """
    rows = []
    for model, F in frames.items():
        Z = F[factors] if isinstance(factors, str) else F["z_eff"][factors]
        for kind in ("pred", "obs"):
            rows.append(_coupling_block(Z, F[f"alpha_{kind}"], fov, within, n_perm,
                                        Model=model, Target="alpha", Kind=kind))
            for ct in F["cell_types"]:
                m = (F["alpha_obs"][ct] > 0).to_numpy()
                if m.sum() < min_cells:
                    print(f"  [warn] {ct}: only {m.sum()} cells with a {ct} neighbour — skipped")
                    continue
                rows.append(_coupling_block(
                    Z[m], F[f"eta_{kind}"].loc[:, ct][m],
                    None if fov is None else np.asarray(fov)[m],
                    None if within is None else np.asarray(within)[m], n_perm,
                    Model=model, Target="eta", Kind=kind, CellType=ct))
    return pd.concat(rows, ignore_index=True)


def _coupling_block(Z, B, fov, within, n_perm, **tags):
    """ρ of one factor set against one niche matrix, + Pearson / within / null columns."""
    ct = tags.pop("CellType", None)
    key = "Z1dim" if ct else "CellType"
    out = _flat(corr_matrix(Z, B, "spearman"), key, "rho")
    out = out.merge(_flat(corr_matrix(Z, B, "pearson"), key, "rho_pearson"), on=["Factor", key])
    if within is not None:
        out = out.merge(_flat(_within_group_corr(Z, B, within), key, "rho_within"),
                        on=["Factor", key])
    else:
        out["rho_within"] = np.nan
    out["CellType" if ct else "Z1dim"] = ct
    _, rho95 = fov_permutation_null(Z, B, fov, n_perm) if fov is not None else (None, np.nan)
    out["rho_null95"] = rho95
    out["passes_null"] = out["rho"].abs() > rho95 if np.isfinite(rho95) else True
    out["n_cells"] = len(Z)
    for k, v in tags.items():
        out[k] = v
    return out


def type_block_coupling(frames, labels, fov=None, n_perm=50, min_cells=200):
    """Each cell-type block of ``z_eff`` vs the niche, **within cells of that type only**.

    With ``gate_mode="hard"`` a cell's other-type block columns are exactly zero and cell type is
    spatially segregated, so a pooled block↔α correlation is near-tautological. Restricting to the
    cells the block is actually active in makes the question honest: *given* a cell of type t, does
    its type-t program track its own niche? Adds a ``Block`` column.
    """
    labels = np.asarray(labels).astype(str)
    rows = []
    for model, F in frames.items():
        for ct in F["cell_types"]:
            own = labels == str(ct)
            if own.sum() < min_cells:
                print(f"  [warn] {ct}: only {own.sum()} cells of this type — skipped")
                continue
            Z = F["z_eff"][[c for c in F["z_eff"].columns if c.startswith(f"{ct}_")]][own]
            f_own = None if fov is None else np.asarray(fov)[own]
            rows.append(_coupling_block(Z, F["alpha_obs"][own], f_own, None, n_perm,
                                        Model=model, Block=ct, Target="alpha", Kind="obs"))
            for nb in F["cell_types"]:
                m = own & (F["alpha_obs"][nb] > 0).to_numpy()
                if m.sum() < min_cells:
                    continue
                rows.append(_coupling_block(
                    Z[m[own]], F["eta_obs"].loc[:, nb][m],
                    None if fov is None else np.asarray(fov)[m], None, n_perm,
                    Model=model, Block=ct, Target="eta", Kind="obs", CellType=nb))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- #
# Coupling plots
# --------------------------------------------------------------------------- #
def _heat(ax, M, title, vmax, stars=None):
    sns.heatmap(M, cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax, ax=ax,
                annot=stars, fmt="", annot_kws=dict(fontsize=7, color="k"),
                cbar_kws=dict(fraction=0.046, label="Spearman ρ"))
    ax.set_title(title, fontsize=9)
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)


def _pivot(sub, cols, values="rho", aggfunc="mean"):
    return sub.pivot_table(index="Factor", columns=cols, values=values, aggfunc=aggfunc)


def plot_z_alpha(coupling, model_order=None, figsize=None):
    """factors × cell types ρ heatmaps — rows = {pred, obs}, cols = model twins.

    ``*`` marks |ρ| above the fov-block permutation 95th percentile. The ``pred`` row is the
    decoder reading itself back (α̂ = f(z)); the ``obs`` row is the claim about the tissue.
    """
    models = model_order or [m for m in MODEL_ORDER if m in set(coupling["Model"])]
    sub = coupling[coupling["Target"] == "alpha"]
    vmax = float(np.nanmax(np.abs(sub["rho"]))) or 1.0
    fig, axes = plt.subplots(2, len(models), figsize=figsize or (4.2 * len(models), 7),
                             squeeze=False)
    for i, kind in enumerate(("pred", "obs")):
        for j, m in enumerate(models):
            s = sub[(sub["Model"] == m) & (sub["Kind"] == kind)]
            M = _pivot(s, "CellType")
            stars = None
            if s["rho_null95"].notna().any():
                s = s.assign(star=s["passes_null"].map({True: "*", False: ""}))
                stars = _pivot(s, "CellType", values="star", aggfunc="first").reindex_like(M)
            _heat(axes[i, j], M, f"{m} — α {'predicted (decoder readout)' if kind=='pred' else 'observed k-NN'}",
                  vmax, stars)
    fig.suptitle("Which factor tracks which niche composition", y=1.0)
    fig.tight_layout()
    return fig


def plot_z_alpha_within(coupling, model_order=None, figsize=None):
    """Pooled vs within-cell-type ρ(z, **observed** α), per twin, + the between-twin difference.

    Row 1 repeats the ``obs`` row of :func:`plot_z_alpha` (pooled ρ). Row 2 is the mean of the
    per-cell-type ρ — the Simpson's-paradox control that strips the "which cell type am I"
    component, so it is the only row that shows a *within*-type niche effect. With two twins a
    third column shows ``model_order[1] − model_order[0]``: red = the later twin couples more
    strongly. Each row has its own colour scale (within ρ is several-fold smaller than pooled).
    """
    models = model_order or [m for m in MODEL_ORDER if m in set(coupling["Model"])]
    sub = coupling[(coupling["Target"] == "alpha") & (coupling["Kind"] == "obs")]
    rows = [("rho", "pooled ρ"), ("rho_within", "within-cell-type ρ")]
    show_delta = len(models) == 2
    ncols = len(models) + int(show_delta)
    fig, axes = plt.subplots(len(rows), ncols, figsize=figsize or (4.2 * ncols, 7), squeeze=False)
    for i, (value, label) in enumerate(rows):
        mats = {m: _pivot(sub[sub["Model"] == m], "CellType", values=value) for m in models}
        vmax = float(np.nanmax([np.nanmax(np.abs(M.to_numpy())) for M in mats.values()])) or 1.0
        for j, m in enumerate(models):
            _heat(axes[i, j], mats[m], f"{m} — {label}\nmax |ρ| {np.nanmax(np.abs(mats[m].to_numpy())):.2f}",
                  vmax)
        if show_delta:
            D = mats[models[1]].abs() - mats[models[0]].abs()
            dmax = float(np.nanmax(np.abs(D.to_numpy()))) or 1.0
            _heat(axes[i, -1], D, f"Δ|ρ| {models[1]} − {models[0]} — {label}\n"
                                  f"mean Δ {np.nanmean(D.to_numpy()):+.3f}", dmax)
    fig.suptitle("Pooled vs within-cell-type niche coupling (observed α)", y=1.0)
    fig.tight_layout()
    return fig


def plot_z_eta(coupling, model="post_spatial", kind="obs", figsize=None):
    """One facet per cell type: factors × stage-1 programs of that neighbour type's state.

    Read a cell as "factor f fires where the <cell type> neighbours run stage-1 program k".
    Masked to cells that have such a neighbour.
    """
    sub = coupling[(coupling["Target"] == "eta") & (coupling["Model"] == model)
                   & (coupling["Kind"] == kind)]
    cts = list(dict.fromkeys(sub["CellType"]))
    vmax = float(np.nanmax(np.abs(sub["rho"]))) or 1.0
    fig, axes = plt.subplots(1, len(cts), figsize=figsize or (4.2 * len(cts), 4), squeeze=False)
    for ax, ct in zip(axes[0], cts):
        s = sub[sub["CellType"] == ct]
        _heat(ax, _pivot(s, "Z1dim"), f"{ct} neighbours (n={s['n_cells'].iloc[0]:,})", vmax)
    fig.suptitle(f"{model} — ρ(factor, η {kind}): what state the neighbours are in", y=1.02)
    fig.tight_layout()
    return fig


def plot_block_niche(coupling, target="alpha", model_order=None, figsize=None):
    """Type-block coupling grid: rows = model twins, cols = blocks (cells of that type only)."""
    models = model_order or [m for m in MODEL_ORDER if m in set(coupling["Model"])]
    sub = coupling[coupling["Target"] == target]
    blocks = list(dict.fromkeys(sub["Block"]))
    vmax = float(np.nanmax(np.abs(sub["rho"]))) or 1.0
    fig, axes = plt.subplots(len(models), len(blocks),
                             figsize=figsize or (4.0 * len(blocks), 3.4 * len(models)),
                             squeeze=False)
    for i, m in enumerate(models):
        for j, b in enumerate(blocks):
            s = sub[(sub["Model"] == m) & (sub["Block"] == b)]
            _heat(axes[i, j], _pivot(s, "CellType" if target == "alpha" else "Z1dim"),
                  f"{m}\nblock {b} within {b} cells (n={s['n_cells'].iloc[0]:,})", vmax)
    fig.suptitle(f"Does a cell type's own program track its own niche? (ρ vs observed {target})",
                 y=1.0)
    fig.tight_layout()
    return fig


def _gini(x):
    """Gini of a non-negative vector, normalised so 0 = spread evenly and 1 = one entry only."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n < 2 or x.sum() <= 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / ((n - 1) * x.sum()))


def plot_coupling_specificity(coupling, model_order=None, figsize=(7, 3)):
    """Per factor, how focused its observed-α coupling is across cell types (Gini of |ρ|).

    High = the factor picks out one neighbour type (interpretable); low = diffuse.
    """
    models = model_order or [m for m in MODEL_ORDER if m in set(coupling["Model"])]
    sub = coupling[(coupling["Target"] == "alpha") & (coupling["Kind"] == "obs")]
    spec = (sub.assign(a=sub["rho"].abs())
               .groupby(["Model", "Factor"])["a"].apply(_gini).rename("gini").reset_index())
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(data=spec, x="Factor", y="gini", hue="Model", hue_order=models,
                palette=dict(zip(models, sns.color_palette("tab10", len(models)))), ax=ax)
    ax.set_title("Niche specificity per factor (Gini of |ρ| over cell types)", fontsize=10)
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    fig.tight_layout()
    return fig, spec


# --------------------------------------------------------------------------- #
# Factor cards — the notebook's answer
# --------------------------------------------------------------------------- #
def gene_labels(adata, symbol_col="feature_name"):
    """``var_names -> symbol`` Series (identity when the panel has no symbol column)."""
    if symbol_col in adata.var:
        return adata.var[symbol_col].astype(str)
    return pd.Series(adata.var_names.astype(str), index=adata.var_names)


def _top_genes(loadings, factor, labels, n):
    """Top-``n`` loaded genes of one factor, indexed by symbol (id when no symbol is known)."""
    s = loadings[factor].nlargest(n)
    names = [str(labels.get(g, g)) for g in s.index]
    return pd.Series(s.to_numpy(), index=names)


def factor_cards(coupling, loadings, stage1_loadings, adata, model="post_spatial",
                 top_k=4, n_genes=10):
    """Rank factors by how strongly they couple to the **observed** niche, then read them out.

    One row per headline factor: its top genes, its strongest α partner (which neighbour type),
    its strongest η partner (that type's stage-1 program) and *that program's* top genes. This is
    the "factor f = cytotoxic genes, macrophage-rich niche, macrophages running program k"
    statement in table form.
    """
    labels = gene_labels(adata)
    sub = coupling[(coupling["Model"] == model) & (coupling["Kind"] == "obs")]
    a = sub[sub["Target"] == "alpha"]
    e = sub[sub["Target"] == "eta"]
    strength = a.assign(a=a["rho"].abs()).groupby("Factor")["a"].max().sort_values(ascending=False)
    rows = []
    for f in strength.index[:top_k]:
        af = a[a["Factor"] == f].loc[lambda d: d["rho"].abs().idxmax()]
        ef = e[e["Factor"] == f].loc[lambda d: d["rho"].abs().idxmax()]
        rows.append(dict(
            Factor=f,
            top_genes=", ".join(_top_genes(loadings, f, labels, n_genes).index),
            alpha_partner=af["CellType"], alpha_rho=round(af["rho"], 3),
            eta_partner=f"{ef['CellType']} / {ef['Z1dim']}", eta_rho=round(ef["rho"], 3),
            eta_program_genes=", ".join(
                _top_genes(stage1_loadings, _z1_col(stage1_loadings, ef["Z1dim"]),
                           labels, n_genes).index),
        ))
    return pd.DataFrame(rows)


def _z1_col(stage1_loadings, z1dim):
    """Map ``Z1_k`` onto stage-1's own loadings column name (``Z_k`` in ``LinearSCVI``)."""
    k = int(str(z1dim).rsplit("_", 1)[-1])
    for c in (f"Z_{k}", f"shared_{k}", f"Z1_{k}", k):
        if c in stage1_loadings.columns:
            return c
    return stage1_loadings.columns[k]


def plot_factor_cards(cards, frames, loadings, stage1_loadings, adata, model="post_spatial",
                      n_genes=10, slide=None, sample_key="sample", panel_h=2.6):
    """One row per card: top genes | α coupling | η coupling (best type) | spatial map of z_f."""
    labels = gene_labels(adata)
    F = frames[model]
    if slide is None:
        slide = adata.obs[sample_key].unique()[0]
    mask = (adata.obs[sample_key] == slide).to_numpy()
    xy = adata.obsm["spatial"][mask]

    fig, axes = plt.subplots(len(cards), 4, figsize=(16, panel_h * len(cards)), squeeze=False)
    for r, card in cards.reset_index(drop=True).iterrows():
        f = card["Factor"]
        g = _top_genes(loadings, f, labels, n_genes)[::-1]
        axes[r, 0].barh(g.index, g.to_numpy(), color="0.3")
        axes[r, 0].set_title(f"{f} — top gene loadings", fontsize=9)
        axes[r, 0].tick_params(labelsize=7)

        z = F["z"][f] if f in F["z"].columns else F["z_eff"][f]
        ra = corr_matrix(z.to_frame(), F["alpha_obs"]).iloc[0]
        axes[r, 1].bar(ra.index, ra.to_numpy(), color=np.where(ra > 0, "#c0392b", "#2874a6"))
        axes[r, 1].axhline(0, color="k", lw=0.6)
        axes[r, 1].set_title(f"ρ(z, α observed) — partner {card['alpha_partner']}", fontsize=9)
        axes[r, 1].tick_params(axis="x", rotation=45, labelsize=7)

        ct = card["alpha_partner"]
        m = (F["alpha_obs"][ct] > 0).to_numpy()
        re_ = corr_matrix(z[m].to_frame(), F["eta_obs"].loc[:, ct][m]).iloc[0]
        axes[r, 2].bar(re_.index, re_.to_numpy(), color="#7d3c98")
        axes[r, 2].axhline(0, color="k", lw=0.6)
        axes[r, 2].set_title(f"ρ(z, η observed) in {ct} niches\n{card['eta_program_genes'][:60]}…",
                             fontsize=8)
        axes[r, 2].tick_params(axis="x", rotation=45, labelsize=7)

        sct = axes[r, 3].scatter(xy[:, 0], xy[:, 1], c=z.to_numpy()[mask], s=1.5, cmap="viridis")
        axes[r, 3].set_aspect("equal"); axes[r, 3].set_xticks([]); axes[r, 3].set_yticks([])
        axes[r, 3].invert_yaxis()          # Xenium y grows downward (image convention)
        axes[r, 3].set_title(f"{f} on slide {slide}", fontsize=9)
        fig.colorbar(sct, ax=axes[r, 3], fraction=0.046)
    fig.suptitle(f"{model} — factor cards: genes → niche partner → partner's program", y=1.0)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Leaderboard inputs
# --------------------------------------------------------------------------- #
def niche_coupling_summary(coupling):
    """Per-twin α/η coupling metrics for the leaderboard.

      ``alpha_coupling_obs`` mean over factors of max |ρ| vs **observed** α  (↑ better)
      ``eta_coupling_obs``   same vs observed η                              (↑ better)
      ``alpha_pred_obs_gap`` mean |ρ_pred| − |ρ_obs|; how much of the coupling is the decoder
                             talking to itself rather than tissue structure  (↓ better)
      ``coupling_specificity`` mean per-factor Gini of |ρ| over cell types   (↑ = interpretable)
    """
    d = coupling.assign(a=coupling["rho"].abs())
    best = d.groupby(["Model", "Target", "Kind", "Factor"])["a"].max().reset_index()
    piv = best.pivot_table(index="Model", columns=["Target", "Kind"], values="a")
    out = pd.DataFrame(index=piv.index)
    out["alpha_coupling_obs"] = piv[("alpha", "obs")]
    out["eta_coupling_obs"] = piv[("eta", "obs")]
    out["alpha_pred_obs_gap"] = piv[("alpha", "pred")] - piv[("alpha", "obs")]
    spec = (d[(d["Target"] == "alpha") & (d["Kind"] == "obs")]
            .groupby(["Model", "Factor"])["a"].apply(_gini).groupby("Model").mean())
    out["coupling_specificity"] = spec
    return out.reset_index()


def block_metadata_assoc(frames, obs, bio_vars, batch_vars, blocks=None):
    """``bm.compute_metadata_assoc`` run once per factor block, tagged with ``Block``.

    Answers "do the per-cell-type blocks track cell type more than the shared block does" —
    the flat version in ``bm`` has no notion of the structured latent.
    """
    detail, summary = [], []
    for model, F in frames.items():
        names = blocks or ["shared", *F["cell_types"]]
        for b in names:
            cols = [c for c in F["z_eff"].columns if c.startswith(f"{b}_")]
            d, s = bm.compute_metadata_assoc({f"{model}|{b}": F["z_eff"][cols].to_numpy()},
                                             obs, bio_vars=bio_vars, batch_vars=batch_vars)
            for t in (d, s):
                t["Model"], t["Block"] = model, b
            detail.append(d); summary.append(s)
    return pd.concat(detail, ignore_index=True), pd.concat(summary, ignore_index=True)


# --------------------------------------------------------------------------- #
# External niche validation (datasets that ship niche/spatial-domain labels)
# --------------------------------------------------------------------------- #
def niche_label_agreement(frames, obs, niche_key="niche", reps=("z", "z_eff", "alpha_pred"),
                          n_clusters=None, groupby=None, seed=0):
    """Agreement between clusters of each representation and published niche labels.

    Unlike every other metric here, this one is **external**: the labels come with the dataset
    (e.g. CosMx NSCLC's nine CellCharter niches), so it is the one place the spatial arms can be
    scored against something the model never saw. ``reps`` names keys of the ``get_niche_frames``
    dict — ``"z"`` (the cell's own state), ``"z_eff"`` (gated structured latent), ``"alpha_pred"``
    (decoded composition) and ``"alpha_obs"`` (the observed k-NN composition, a model-free
    reference) are the useful ones.

    One MiniBatchKMeans per (twin, rep) on z-scored columns, ``n_clusters`` defaulting to the
    number of niche categories. ``groupby`` (e.g. ``obs['sample']``) adds per-slide rows scoring
    the *same* global clustering restricted to that slide, so a gain carried by one section is
    visible. Returns tidy ``(Model, rep, group, n_cells, ari, nmi)``.
    """
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    truth = obs[niche_key].astype(str)
    k = n_clusters or truth.nunique()
    groups = None if groupby is None else pd.Series(groupby).astype(str)
    rows = []
    for model, F in frames.items():
        for rep in reps:
            M = F[rep]
            idx = M.index if isinstance(M, pd.DataFrame) else obs.index
            X = np.asarray(M, dtype=np.float64)
            X = (X - X.mean(0)) / (X.std(0) + 1e-12)
            pred = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10,
                                   batch_size=4096).fit_predict(X)
            y = truth.reindex(idx).to_numpy()
            parts = [("all", slice(None))]
            if groups is not None:
                g = groups.reindex(idx).to_numpy()
                parts += [(name, g == name) for name in pd.unique(g)]
            for name, m in parts:
                yt, yp = y[m], pred[m]
                rows.append(dict(Model=model, rep=rep, group=name, n_cells=len(yt),
                                 ari=adjusted_rand_score(yt, yp),
                                 nmi=normalized_mutual_info_score(yt, yp)))
    return pd.DataFrame(rows)


def plot_niche_agreement(df, model_order=None, metric="ari", figsize=(5, 3)):
    """Grouped bar of the pooled (``group == "all"``) agreement, one bar group per representation."""
    order = [m for m in (model_order or MODEL_ORDER) if m in set(df["Model"])]
    d = df[df["group"] == "all"]
    palette = dict(zip(order, sns.color_palette("tab10", len(order))))
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(data=d, x="rep", y=metric, hue="Model", hue_order=order, palette=palette, ax=ax)
    piv = d.pivot_table(index="rep", columns="Model", values=metric)
    delta = ((piv[order[-1]] - piv[order[0]]).max()
             if len(order) > 1 and set(order) <= set(piv.columns) else float("nan"))
    ax.set_title(f"Niche-label {metric.upper()}: best rep gains {delta:+.3f} with the spatial arms",
                 fontsize=9)
    ax.set_xlabel(""); ax.legend(fontsize=7)
    fig.tight_layout()
    return fig
