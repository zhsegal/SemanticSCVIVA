"""Human spleen Xenium Prime 5K (Thayer et al. 2026, GEO GSE326743): 7 donors, author 4-level cell types.

    python notebooks/v3/build_spleen_xe5k.py [--download]

Per sample: ``cell_feature_matrix.h5`` + ``cells.parquet.gz`` + ``annotations.csv.gz`` (GEO sample supplements) ->
``Data/spleen_xe5k.h5ad`` (layers["counts"], obs sample / Level_1..4 / cell_type = Level_4, obsm["spatial"]; "Low
quality" cells dropped) and ``cache/spleen_xe5k/geneformer.pt`` (rows of the human 5K map by symbol, zeros for genes
without an embedding).
"""
from __future__ import annotations

import argparse
import gzip
import io
import subprocess
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "Data/GSE326743_raw"
SAMPLES = {"SPLN07": "GSM9638040", "SPLN14": "GSM9638041", "SPLN21": "GSM9638042", "SPLN24": "GSM9638043",
           "SPLN30": "GSM9638044", "SPLN43": "GSM9638045", "SPLN44": "GSM9638046"}
FILES = ("annotations.csv.gz", "cell_feature_matrix.h5", "cells.parquet.gz")


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for s, g in SAMPLES.items():
        for f in FILES:
            dst = RAW / f"{g}_{s}_{f}"
            if dst.exists() and dst.stat().st_size > 0:
                continue
            url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{g[:7]}nnn/{g}/suppl/{dst.name}"
            subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "5", "-o", str(dst) + ".part", url], check=True)
            (RAW / (dst.name + ".part")).rename(dst)
            print(f"got {dst.name} {dst.stat().st_size / 1e6:.1f} MB", flush=True)


def build():
    parts = []
    for s, g in SAMPLES.items():
        a = sc.read_10x_h5(RAW / f"{g}_{s}_cell_feature_matrix.h5")
        a.var_names_make_unique()
        import polars as pl      # pyarrow in this env fails on the file's ZSTD pages
        cells = pl.read_parquet(io.BytesIO(gzip.open(RAW / f"{g}_{s}_cells.parquet.gz").read()),
                                columns=["cell_id", "x_centroid", "y_centroid", "transcript_counts", "cell_area",
                                         "nucleus_area"]).to_pandas()
        cells["cell_id"] = cells["cell_id"].astype(str)
        cells = cells.set_index("cell_id").reindex(a.obs_names)
        ann = pd.read_csv(RAW / f"{g}_{s}_annotations.csv.gz", dtype=str).set_index("cell_id")
        print(s, a.shape, "annotated", ann.index.isin(a.obs_names).sum(), "of", len(ann), list(ann.columns), flush=True)
        a = a[a.obs_names.isin(ann.index)].copy()
        a.obs = ann.reindex(a.obs_names).copy()
        a.obs["sample"] = s
        a.obsm["spatial"] = cells.loc[a.obs_names, ["x_centroid", "y_centroid"]].to_numpy(np.float32)
        for c in ("transcript_counts", "cell_area", "nucleus_area"):
            if c in cells:
                a.obs[c] = cells.loc[a.obs_names, c].to_numpy()
        a.obs_names = s + "_" + a.obs_names
        parts.append(a)
    adata = ad.concat(parts, join="inner")
    low = adata.obs.filter(like="Level_").apply(lambda c: c.str.contains("low quality", case=False, na=True)).any(axis=1)
    print(f"{adata.n_obs} cells; dropping {int(low.sum())} low-quality / unlabelled", flush=True)
    adata = adata[~low.to_numpy()].copy()
    adata.X = sp.csr_matrix(adata.X).astype(np.float32)
    adata.layers["counts"] = adata.X.copy()
    adata.obs["cell_type"] = adata.obs["Level_4_Annotations"].astype("category")
    for c in adata.obs.columns:
        if adata.obs[c].dtype == object:
            adata.obs[c] = adata.obs[c].astype("category")
    for lv in ("Level_2_Annotations", "Level_3_Annotations", "Level_4_Annotations"):
        print(pd.crosstab(adata.obs[lv], adata.obs["sample"]).assign(total=lambda t: t.sum(1)).to_string(), flush=True)
    print("median counts / cell per sample:\n",
          pd.Series(np.asarray(adata.X.sum(1)).ravel(), index=adata.obs["sample"].to_numpy()).groupby(level=0).median())
    adata.write_h5ad(ROOT / "Data/spleen_xe5k.h5ad")

    sm = torch.load(ROOT / "cache/mm_xenium/geneformer.pt", weights_only=False)
    row = {g: i for i, g in enumerate(sm["genes"])}
    M = torch.zeros(adata.n_vars, sm["map"].shape[1])
    hit = [i for i, g in enumerate(adata.var_names) if g in row]
    M[hit] = sm["map"][[row[adata.var_names[i]] for i in hit]].float()
    out = ROOT / "cache/spleen_xe5k"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"map": M, "genes": list(adata.var_names)}, out / "geneformer.pt")
    print(f"wrote spleen_xe5k.h5ad {adata.shape}; embedding rows {len(hit)} of {adata.n_vars} "
          f"(nonzero {(M.norm(dim=1) > 0).sum().item()})", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    if a.download:
        download()
    build()
