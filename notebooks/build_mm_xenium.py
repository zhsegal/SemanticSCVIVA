"""Build the multiple-myeloma Xenium AnnData (GSE299207, Ctrl vs MM) for notebook 06.

GSE299207 -- Yip RKH et al., "Profiling the spatial architecture of multiple myeloma in human
bone marrow trephine biopsy specimens with spatial transcriptomics", Blood 2025;146(15):1837-1849
(PMID 40643106).

Only the Ctrl and MM arms are used, 4 vs 6 donors, so the donor-level Ctrl/MM contrast has
C(10,4)=210 label arrangements -> a two-sided Mann-Whitney can reach p=0.0095. (3 vs 4 would cap
the best achievable p at 2/35=0.057, i.e. nothing could ever be significant.)

All 10 samples are Onboard Analysis v3.0.0.015 on the Xenium Human 5K Pan Tissue & Pathways panel,
so the gene panel and the `cells.csv` schema are identical across samples. The GSE299207 series
tarball is 86 GB, but 74 GB of that is OME-TIFF morphology -- we pull only the two files per sample
that matter (~0.2 GB total) straight from the per-GSM FTP directories.

Run this ONCE on a compute node. Do NOT run it on the login node.

    bsub -q medium -n 4 -R "rusage[mem=64000]" python notebooks/build_mm_xenium.py

Output: <ROOT>/Data/mm_xenium_ctrl_mm.h5ad
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------

GEO_SAMPLE = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9035nnn"
OUT_NAME = "mm_xenium_ctrl_mm.h5ad"

# (gsm, label, condition, sex) -- 4 Ctrl vs 6 MM, sex-balanced within each arm.
# Excluded from the series on purpose: MGUS-1/2 and SM-1..5 (other disease stages, not this
# contrast), GSM9035044 (RM, 377-plex panel -- cannot share a gene panel), GSM9035090 (mouse).
SAMPLES = [
    ("GSM9035023", "Ctrl-1", "Ctrl", "M"),
    ("GSM9035024", "Ctrl-2", "Ctrl", "F"),
    ("GSM9035025", "Ctrl-3", "Ctrl", "F"),
    ("GSM9035026", "Ctrl-4", "Ctrl", "M"),
    ("GSM9035032", "MM-4", "MM", "M"),
    ("GSM9035033", "MM-5", "MM", "M"),
    ("GSM9035035", "MM-7", "MM", "F"),
    ("GSM9035036", "MM-8", "MM", "M"),
    ("GSM9035037", "MM-9", "MM", "F"),
    ("GSM9035038", "MM-10", "MM", "F"),
]

EXCLUDED = "MGUS-1/2, SM-1..5 (other stages); GSM9035044 RM (377-plex panel); GSM9035090 (mouse)"

N_PANEL_GENES = 5001          # Xenium Human 5K Pan Tissue & Pathways; rest of the h5 is controls
MIN_COUNTS = 60               # paper's QC: < 60 total transcripts ...
MIN_GENES = 50                # ... or < 50 detected genes
TILE_UM = 500                 # synthetic FOV tile edge, in microns -- see build_fov_id()

CELLS_COLS = ["cell_id", "x_centroid", "y_centroid", "transcript_counts", "total_counts",
              "cell_area", "nucleus_area", "nucleus_count"]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

def find_run_root() -> Path:
    """First parent directory containing `cache/` or `Data/` (mirrors the notebooks)."""
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "cache").is_dir() or (p / "Data").is_dir():
            return p
    raise RuntimeError("could not locate a run root containing cache/ or Data/")


def fetch(url: str, dest: Path) -> Path:
    if dest.exists():
        print(f"[skip] {dest.name} already present ({dest.stat().st_size / 1e6:.0f} MB)")
        return dest
    print(f"[get ] {url} -> {dest}")
    subprocess.run(["curl", "-fSL", "-o", str(dest), url], check=True)
    return dest


def build_fov_id(sample: str, coords: np.ndarray) -> np.ndarray:
    """Synthetic FOV blocks: Xenium has no FOV concept, but the permutation null needs blocks.

    ``utils.fov_permutation_null`` shuffles ``A`` in contiguous runs of one ``groups`` value to
    build a spatially-blocked null. Given fewer than two blocks it returns ``(array([]), nan)`` and
    ``z_niche_coupling`` then sets ``passes_null = True`` unconditionally -- every coupling would
    silently "pass". So we tile the section on a ``TILE_UM`` grid; 500 um matches the CosMx FOV edge
    used in notebooks 04/05, keeping the null comparable across datasets.
    """
    tx = np.floor(coords[:, 0] / TILE_UM).astype(int)
    ty = np.floor(coords[:, 1] / TILE_UM).astype(int)
    return np.array([f"{sample}_{x}_{y}" for x, y in zip(tx, ty)])


def read_sample(raw_dir: Path, gsm: str, label: str) -> tuple[ad.AnnData, pd.DataFrame]:
    """Download + read one Xenium sample; returns (gene-expression AnnData, cells metadata)."""
    stem = f"{gsm}_{label}"
    base = f"{GEO_SAMPLE}/{gsm}/suppl/{stem}"
    h5 = fetch(f"{base}_cell_feature_matrix.h5", raw_dir / f"{stem}_cell_feature_matrix.h5")
    csv = fetch(f"{base}_cells.csv.gz", raw_dir / f"{stem}_cells.csv.gz")

    a = sc.read_10x_h5(h5, gex_only=False)
    a.var_names_make_unique()
    ft = a.var["feature_types"].value_counts()
    n_gex = int(ft.get("Gene Expression", 0))
    if n_gex != N_PANEL_GENES:
        raise ValueError(f"{label}: {n_gex} Gene Expression features, expected {N_PANEL_GENES}; "
                         f"feature_types = {ft.to_dict()}")
    a = a[:, (a.var["feature_types"] == "Gene Expression").to_numpy()].copy()

    meta = pd.read_csv(csv, usecols=CELLS_COLS)
    missing = set(a.obs_names) - set(meta["cell_id"])
    if missing:
        raise ValueError(f"{label}: {len(missing)} h5 barcodes absent from cells.csv.gz")
    meta = meta.set_index("cell_id").reindex(a.obs_names)
    print(f"  {label}: {a.n_obs:,} cells x {a.n_vars} genes "
          f"(dropped {int(ft.sum()) - n_gex:,} control/unassigned/deprecated codewords)")
    return a, meta


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

def main() -> None:
    root = find_run_root()
    data_dir = root / "Data"
    raw_dir = data_dir / "GSE299207_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / OUT_NAME
    print(f"root={root}\nout ={out_path}\n")

    mats, obs_blocks, coord_blocks, gene_ref, var_ref = [], [], [], None, None

    for gsm, label, condition, sex in SAMPLES:
        a, meta = read_sample(raw_dir, gsm, label)

        if gene_ref is None:
            gene_ref, var_ref = list(a.var_names), a.var.copy()
        elif list(a.var_names) != gene_ref:
            raise ValueError(f"gene panel of {label} differs from {SAMPLES[0][1]} "
                             f"({len(set(a.var_names) ^ set(gene_ref))} symmetric-difference genes)")

        coords = meta[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)
        obs = pd.DataFrame(index=pd.Index([f"{label}_{b}" for b in a.obs_names], name=None))
        obs["sample"] = label
        obs["condition"] = condition
        obs["donor"] = label          # one trephine per patient -> donor == sample
        obs["sex"] = sex
        obs["gsm"] = gsm
        obs["fov_id"] = build_fov_id(label, coords)
        obs["n_counts_pub"] = meta["transcript_counts"].to_numpy()
        obs["total_counts_pub"] = meta["total_counts"].to_numpy()
        obs["cell_area"] = meta["cell_area"].to_numpy(dtype=np.float32)
        obs["nucleus_area"] = meta["nucleus_area"].to_numpy(dtype=np.float32)
        obs["nucleus_count"] = meta["nucleus_count"].to_numpy()

        mats.append(sp.csr_matrix(a.X))
        obs_blocks.append(obs)
        coord_blocks.append(coords)
        del a

    X = sp.vstack(mats, format="csr")
    obs = pd.concat(obs_blocks)
    coords = np.vstack(coord_blocks)
    del mats, obs_blocks, coord_blocks
    print(f"\n[expr] {X.shape[0]:,} cells x {X.shape[1]} genes")

    # ---- filters ----------------------------------------------------------------------
    # Computed from the gene-expression matrix itself, not the deposited `total_counts`, which
    # also sums control/unassigned codewords.
    n_counts = np.asarray(X.sum(1)).ravel()
    n_genes = np.asarray((X > 0).sum(1)).ravel()
    keep = (n_counts >= MIN_COUNTS) & (n_genes >= MIN_GENES)
    print(f"[filt] counts >= {MIN_COUNTS} and genes >= {MIN_GENES}: "
          f"{len(keep):,} -> {int(keep.sum()):,} cells ({1 - keep.mean():.1%} dropped)")
    X, obs, coords = X[keep], obs[keep].copy(), coords[keep]
    obs["n_counts"] = n_counts[keep]
    obs["n_genes"] = n_genes[keep]

    for c in ["sample", "condition", "donor", "sex", "gsm", "fov_id"]:
        obs[c] = obs[c].astype("category")

    # ---- assemble ---------------------------------------------------------------------
    var = pd.DataFrame(index=pd.Index(gene_ref, name=None))
    var["feature_name"] = gene_ref                        # utils.gene_labels / block_enrichment
    var["gene_id"] = var_ref["gene_ids"].to_numpy()       # Ensembl -> Geneformer var_id_key

    adata = ad.AnnData(X=X.astype(np.float32), obs=obs, var=var)
    adata.layers["counts"] = adata.X.copy()
    adata.obsm["spatial"] = coords
    adata.uns["source"] = {
        "accession": "GSE299207",
        "title": "Profiling the spatial architecture of multiple myeloma in human bone marrow "
                 "trephine biopsy specimens with spatial transcriptomics",
        "citation": "Yip RKH et al., Blood 2025;146(15):1837-1849 (PMID 40643106)",
        "platform": "10x Xenium In Situ, Human 5K Pan Tissue & Pathways panel (5001 genes)",
        "segmentation": "10x multimodal, boundary stain ATP1A1+CD45+E-Cadherin (as deposited)",
        "spatial_units": "microns (x_centroid/y_centroid); NOTE: CRC/NSCLC used global pixels",
        "samples": ["|".join(s) for s in SAMPLES],   # h5ad uns cannot hold a list of dicts
        "excluded": EXCLUDED,
        "fov_id": f"synthetic {TILE_UM} um grid tile (Xenium has no FOV)",
        "filters": {"min_counts": MIN_COUNTS, "min_genes": MIN_GENES},
    }

    # ---- checks -----------------------------------------------------------------------
    d = adata.X.data
    assert np.all(d == np.floor(d)), "X is not integer counts"
    assert adata.n_vars == N_PANEL_GENES, adata.n_vars
    assert adata.obsm["spatial"].shape[1] == 2
    assert adata.obs["sample"].nunique() == len(SAMPLES), adata.obs["sample"].value_counts()
    assert adata.obs["condition"].nunique() == len({s[2] for s in SAMPLES})
    assert adata.obs_names.is_unique
    # the fov-block permutation null in utils needs many blocks, else every coupling "passes"
    assert adata.obs["fov_id"].nunique() > 20, adata.obs["fov_id"].nunique()
    assert not adata.obs[["sample", "condition", "donor", "fov_id"]].isna().any().any()

    print(f"\n[done] {adata.shape[0]:,} cells x {adata.shape[1]} genes")
    print(f"       {adata.obs['sample'].nunique()} samples, "
          f"{adata.obs['fov_id'].nunique()} synthetic fov tiles")
    print("\ncells per sample:\n",
          adata.obs.groupby("sample", observed=True)[["condition", "sex"]]
          .agg(lambda s: s.iloc[0]).assign(
              cells=adata.obs["sample"].value_counts()).to_string())
    print("\ncondition:\n", adata.obs["condition"].value_counts().to_string())

    adata.write_h5ad(out_path, compression="gzip")
    print(f"\nwrote {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)")
    print(f"(the per-sample h5/csv in {raw_dir} can be deleted once this is built)")


if __name__ == "__main__":
    sys.exit(main())
