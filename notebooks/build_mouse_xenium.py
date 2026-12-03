"""Build the mouse BCMA CAR-T bone-marrow Xenium AnnData for notebook 09.

Inputs: three resolVI-processed slides in ``notebooks/data/`` (same experiment as the
MyelomaProject mouse scRNA atlas; mouse IDs = "Old mice ID" in
``MyelomaProject/Data/monoclonal_protein_data.csv``):

    slide                      mice     scRNA sample        day  outcome
    00095142_81_86_bcma_a      81, 86   MmMI033, MmMI034    50   BCMA_R_Relapse
    00095479_90_91_bcma_a      90, 91   MmMI027, MmMI028    15   BCMA_R_noFU
    00095488_496_bcma_c        496      MmMI050             90   BCMA_R_Relapse

Two slides carry two bone sections (one per mouse) with no mouse key. They are separated
spatially (connected components of the occupancy grid) into ``<region>_A`` / ``_B``; which
section is which mouse is not known yet, so ``sample`` stays generic.

Only ``layers/counts``, ``obs``, ``obsm/spatial`` and ``var`` are read (h5py + read_elem):
the dense ``resolvi_corrected`` layer (~4 GB on 496) is never loaded. The upstream
per-slide labels are kept as ``*_provided`` for comparison only -- notebook 09 re-annotates.

Also builds the mouse->human->Geneformer semantic map (PyImpulseDE ``build_orthology_map``,
the same path the mouse scRNA structural models used) and caches it in the
``{"map", "genes"}`` format ``benchmark_helpers.get_or_build_geneformer_map`` reads.

Run on a compute node, never the login node:

    bsub < notebooks/jobs_mouse_build.sh              # full
    python notebooks/build_mouse_xenium.py --smoke    # 7k cells/slide, separate output

Output: <ROOT>/Data/mouse_xenium_bcma.h5ad, <ROOT>/cache/mouse_xenium/geneformer.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem
from scipy import ndimage
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parent.parent          # .../SemanticSCVIVA
ROOT = REPO.parent                                     # .../zvise  (holds Data/ + cache/)
IN_DIR = REPO / "notebooks" / "data"
CACHE = ROOT / "cache/mouse_xenium"
PYIMPULSE_NB = ROOT / "PyImpulseDE" / "notebooks"

OUT_NAME = "mouse_xenium_bcma.h5ad"
SMOKE_NAME = "mouse_xenium_bcma.smoke.h5ad"
SMOKE_PER_SLIDE = 7000

# (file stem, region, mice, scRNA mouse ids, day, Category)
SLIDES = [
    ("00095142_81_86_bcma_a", "81_86", ("81", "86"), ("MmMI033", "MmMI034"), 50, "BCMA_R_Relapse"),
    ("00095479_90_91_bcma_a", "90_91", ("90", "91"), ("MmMI027", "MmMI028"), 15, "BCMA_R_noFU"),
    ("00095488_496_bcma_c", "496", ("496",), ("MmMI050",), 90, "BCMA_R_Relapse"),
]
SUFFIX = ".qc_minimal_common_v1.resolvi.h5ad"

GRID_UM = 50                  # occupancy grid for the section split
GRID_MIN_CELLS = 5            # a bin counts as tissue at >= this many cells
GRID_OPEN_ITERS = 2           # tuned on both two-mouse slides: exactly 2 large components each
TILE_UM = 500                 # synthetic FOV tile edge -- see build_fov_id()
MIN_SECTION_FRAC = 0.15       # a two-mouse slide whose smaller section is below this is a bad split

OBS_KEEP = {                  # source column -> output column
    "cell_id": "cell_id",
    "cell_area": "cell_area",
    "nucleus_area": "nucleus_area",
    "segmentation_method": "segmentation_method",
    "true_proportion": "resolvi_true_proportion",
    "cell_type": "cell_type_provided",
    "lineage": "lineage_provided",
    "cell_type_status": "cell_type_status_provided",
    "knn_vote_fraction": "knn_vote_fraction_provided",
    "label_source": "label_source_provided",
}


def build_fov_id(sample: str, coords: np.ndarray) -> np.ndarray:
    """Synthetic 500 um FOV tiles for the blocked permutation null (as in build_mm_xenium.py)."""
    tx = np.floor(coords[:, 0] / TILE_UM).astype(int)
    ty = np.floor(coords[:, 1] / TILE_UM).astype(int)
    return np.array([f"{sample}_{x}_{y}" for x, y in zip(tx, ty)])


def split_sections(coords: np.ndarray, n: int) -> np.ndarray:
    """Label each cell with one of ``n`` bone sections (0..n-1), A = smaller centroid on the split axis.

    Dense bins (>= GRID_MIN_CELLS cells), opened to cut the sparse bridges between sections
    (90_91 is one component without this), then connected components; the ``n`` largest are the
    sections and every other cell goes to the section of its nearest section cell.
    """
    if n == 1:
        return np.zeros(len(coords), int)
    ij = np.floor((coords - coords.min(0)) / GRID_UM).astype(int)
    cnt = np.zeros(ij.max(0) + 1, int)
    np.add.at(cnt, (ij[:, 0], ij[:, 1]), 1)
    occ = ndimage.binary_opening(cnt >= GRID_MIN_CELLS, iterations=GRID_OPEN_ITERS)
    lab, n_comp = ndimage.label(occ)
    cell_comp = lab[ij[:, 0], ij[:, 1]]
    sizes = np.bincount(cell_comp, minlength=n_comp + 1)
    sizes[0] = 0
    big = np.argsort(sizes)[::-1][:n]
    if (sizes[big] == 0).any():
        raise ValueError(f"found {n_comp} components, need {n}")

    sec = np.full(len(coords), -1)
    for k, c in enumerate(big):
        sec[cell_comp == c] = k
    rest = sec < 0
    if rest.any():
        tree = cKDTree(coords[~rest])
        _, nn = tree.query(coords[rest])
        sec[rest] = sec[~rest][nn]

    cent = np.array([coords[sec == k].mean(0) for k in range(n)])
    axis = int(np.argmax(np.ptp(cent, axis=0)))
    order = np.argsort(cent[:, axis])
    remap = np.empty(n, int)
    remap[order] = np.arange(n)
    sec = remap[sec]

    frac = np.bincount(sec, minlength=n) / len(sec)
    print(f"    split on axis {'xy'[axis]}: {n_comp} components, "
          f"section fractions {np.round(frac, 3).tolist()}, "
          f"{int(rest.sum()):,} debris cells reassigned")
    if frac.min() < MIN_SECTION_FRAC:
        raise ValueError(f"section split looks wrong: fractions {frac}")
    return sec


def read_slide(path: Path, n_sections: int, smoke: bool, rng: np.random.Generator):
    with h5py.File(path, "r") as h:
        obs = read_elem(h["obs"])
        var = read_elem(h["var"])
        X = read_elem(h["layers/counts"])
        coords = h["obsm/spatial"][:].astype(np.float32)
    X = sp.csr_matrix(X, dtype=np.float32)
    sec = split_sections(coords, n_sections)              # on all cells: the split is density-based
    if smoke:
        idx = np.sort(rng.choice(X.shape[0], min(SMOKE_PER_SLIDE, X.shape[0]), replace=False))
        X, obs, coords, sec = X[idx], obs.iloc[idx], coords[idx], sec[idx]
    return X, obs, var, coords, sec


def build_semantic_map(genes: list[str]):
    """Mouse symbols -> (n_genes, 1152) Geneformer rows; unmapped genes get zero rows."""
    import torch
    sys.path.insert(0, str(PYIMPULSE_NB))
    from analysis_utils import build_orthology_map

    CACHE.mkdir(parents=True, exist_ok=True)
    ortho = build_orthology_map(genes, cache_dir=CACHE)
    emb = ortho["aligned_map"]
    row = {g: i for i, g in enumerate(ortho["matched_mouse"])}
    sm = torch.zeros(len(genes), emb.shape[1], dtype=emb.dtype)
    hit = [i for i, g in enumerate(genes) if g in row]
    sm[hit] = emb[[row[genes[i]] for i in hit]]
    human = dict(zip(ortho["matched_mouse"], ortho["matched_human_sym"]))
    print(f"[map ] Geneformer: {len(hit)}/{len(genes)} genes mapped ({len(hit) / len(genes):.1%}); "
          f"tiers {ortho['tier_counts']}")
    return sm, np.isin(np.arange(len(genes)), hit), [human.get(g, "") for g in genes]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_PER_SLIDE} cells/slide, separate output")
    ap.add_argument("--skip-map", action="store_true", help="do not build the Geneformer map")
    args = ap.parse_args()

    out_path = ROOT / "Data" / (SMOKE_NAME if args.smoke else OUT_NAME)
    map_path = CACHE / "geneformer.pt"
    print(f"in  ={IN_DIR}\nout ={out_path}\n")
    rng = np.random.default_rng(0)

    # Gene panel first, so the (network-dependent) orthology step fails fast.
    with h5py.File(IN_DIR / f"{SLIDES[0][0]}{SUFFIX}", "r") as h:
        gene_ref = list(read_elem(h["var"]).index)
    if not args.skip_map:
        smap, gf_mapped, human_sym = build_semantic_map(gene_ref)

    mats, obs_blocks, coord_blocks, var_ref = [], [], [], None
    for stem, region, mice, sc_ids, day, category in SLIDES:
        path = IN_DIR / f"{stem}{SUFFIX}"
        print(f"[read] {path.name}")
        X, obs_src, var, coords, sec = read_slide(path, len(mice), args.smoke, rng)
        if list(var.index) != gene_ref:
            raise ValueError(f"{stem}: gene panel differs from {SLIDES[0][0]}")
        var_ref = var if var_ref is None else var_ref

        names = [region] if len(mice) == 1 else [f"{region}_{c}" for c in "AB"]
        section = np.array(names)[sec]

        obs = obs_src[list(OBS_KEEP)].rename(columns=OBS_KEEP).copy()
        obs.index = pd.Index([f"{s}_{c}" for s, c in zip(section, obs["cell_id"].astype(str))])
        obs["sample"] = section
        obs["slide"] = stem
        obs["region"] = region
        obs["mice"] = ",".join(mice)          # per-section identity still unknown
        obs["sc_mice"] = ",".join(sc_ids)
        obs["timepoint"] = day
        obs["Category"] = category
        obs["fov_id"] = build_fov_id(region, coords)
        for k, v in pd.Series(section).value_counts().sort_index().items():
            print(f"    {k}: {v:,} cells")

        mats.append(X)
        obs_blocks.append(obs)
        coord_blocks.append(coords)

    X = sp.vstack(mats, format="csr")
    obs = pd.concat(obs_blocks)
    coords = np.vstack(coord_blocks)
    del mats, obs_blocks, coord_blocks
    obs["n_counts"] = np.asarray(X.sum(1)).ravel()
    obs["n_genes"] = np.asarray((X > 0).sum(1)).ravel()
    for c in ["sample", "slide", "region", "mice", "sc_mice", "Category", "fov_id",
              "segmentation_method", "cell_type_provided", "lineage_provided",
              "cell_type_status_provided", "label_source_provided"]:
        obs[c] = obs[c].astype("category")

    var = pd.DataFrame(index=pd.Index(gene_ref, name=None))
    var["feature_name"] = gene_ref
    var["gene_id"] = var_ref["gene_ids"].to_numpy()        # ENSMUSG
    if not args.skip_map:
        var["gf_mapped"] = gf_mapped
        var["human_symbol"] = human_sym

    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.layers["counts"] = adata.X.copy()
    adata.obsm["spatial"] = coords
    adata.uns["source"] = {
        "experiment": "MyelomaProject mouse BCMA CAR-T, bone marrow, 10x Xenium mouse 5K panel",
        "inputs": [s[0] + SUFFIX for s in SLIDES],
        "upstream": "qc_minimal_common_v1 + resolVI (labels kept as *_provided, not used)",
        "spatial_units": "microns",
        "sample": "bone section; two-mouse slides split spatially into _A/_B (mouse unknown)",
        "fov_id": f"synthetic {TILE_UM} um grid tile (Xenium has no FOV)",
    }

    d = adata.X.data
    assert np.all(d == np.floor(d)), "counts are not integers"
    assert adata.obs_names.is_unique
    assert adata.obs["sample"].nunique() == sum(len(s[2]) for s in SLIDES)
    assert adata.obs["fov_id"].nunique() > 20, adata.obs["fov_id"].nunique()
    assert (adata.obs["n_counts"] > 0).all()

    print(f"\n[done] {adata.n_obs:,} cells x {adata.n_vars} genes, "
          f"{adata.obs['fov_id'].nunique()} fov tiles")
    print(adata.obs.groupby("sample", observed=True)
          .agg(cells=("n_counts", "size"), median_counts=("n_counts", "median"),
               median_genes=("n_genes", "median"), day=("timepoint", "first"),
               Category=("Category", "first")).to_string())

    adata.write_h5ad(out_path, compression="gzip")
    print(f"\nwrote {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)")

    if not args.skip_map and not args.smoke:
        import torch
        torch.save({"map": smap, "genes": gene_ref}, map_path)
        print(f"wrote {map_path} {tuple(smap.shape)}")


if __name__ == "__main__":
    sys.exit(main())
