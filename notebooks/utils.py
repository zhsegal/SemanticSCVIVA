"""Analysis helpers for the SemanticSCVIVA notebooks (02, 03).

Thin wrappers over ``benchmark_modalities`` (imported as ``bm``) — model code lives in the
fork, this repo is analysis only. Two groups:

  * §5 plots  — ``plot_loadings_heatmap``, ``plot_spatial_factor_intensities``.
  * §6 bench  — per-block MSigDB enrichment (shared block → Hallmark; each per-cell-type block
                → its own C2/C7) reported per cell type and pooled, plus the leaderboard.

Requires the fork notebooks dir on ``sys.path`` (for ``benchmark_modalities``).
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.multitest import multipletests

import benchmark_modalities as bm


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
                      meta_summary):
    """One row per twin across all modalities, incl. shared-H and pooled-type enrichment."""
    lb = pd.DataFrame({"Model": model_names}).set_index("Model")
    spm = sparsity_summary.set_index("Model")
    lb["sparsity_gini_support"] = spm["gini_support"]
    lb["frac_genes_used"] = spm["frac_used"]
    lb["mean_abs_collin"] = collin_summary.set_index("Model")["mean_abs_offdiag"]
    sh = per_type[per_type["Block"] == "shared"].set_index("Model")
    lb["bestprog_shared_H_medianER"] = sh["median_ER_sig"]
    pt = pooled[pooled["Block"] == "all_types"]
    lb["bestprog_pooled_medianER"] = pt.groupby("Model")["median_ER_sig"].max()
    lb["meta_bio_minus_batch"] = meta_summary.set_index("Model")["bio_minus_batch"]
    return lb.reset_index()
