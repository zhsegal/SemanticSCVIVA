"""Single-cell-type SemanticSCVIVA: all-cell preparation (docs/V3_TRACKING.md).

    python notebooks/v3/prep_single_type.py --dataset human_bm --step resolvi   # GPU, hours
    python notebooks/v3/prep_single_type.py --dataset human_bm --step prep      # GPU, ~1 h
    python notebooks/v3/prep_single_type.py --dataset human_bm --step prep --counts raw   # -> human_bm_raw

``resolvi``  resolVI on all cells -> corrected integer counts (Poisson draw from the corrected rate).
``prep``     stage-1 scVI on all cells (corrected counts) -> labels -> alpha/eta targets on all cells ->
             classical-monocyte sub-split -> ``cache/<dataset>_st/prep/{sub.h5ad, semantic_map.pt, *.csv}``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch

import scvi
import st_lib as L

ROOT = L.ROOT
REPO = L.REPO
MIN_CLASSICAL = 15_000

DATASETS = {
    "human_bm": dict(
        h5ad=ROOT / "Data/mm_xenium_all21.h5ad",
        labels_from=ROOT / "Data/mm_xenium_ctrl_mm_annotated.h5ad",   # 10 of the 21 samples carry labels
        map=ROOT / "cache/mm_xenium/geneformer.pt",
        mono_parent="Myeloid",
        min_classical=MIN_CLASSICAL,
        classical=["CD14", "FCN1", "SELL", "CCR2", "S100A12", "VCAN", "LYZ", "S100A8", "S100A9", "CSF3R"],
        other=["FCGR3A", "CX3CR1", "CD163", "MARCO", "MRC1", "C1QA", "C1QB", "C1QC", "VCAM1", "CD1C", "CLEC10A",
               "FCER1A", "CLEC9A", "LILRA4", "SIGLEC1", "MS4A7", "FOLR2"],
    ),
    "mouse_bm": dict(
        h5ad=ROOT / "Data/mouse_xenium_bcma_annotated.h5ad",
        drop_types=("Unassigned",),
        # resolVI was run upstream: dense corrected-rate layer in the per-slide files, keyed by (slide, cell_id)
        resolvi_slides=REPO / "notebooks/data",
        resolvi_stems={"81_86": "00095142_81_86_bcma_a", "90_91": "00095479_90_91_bcma_a",
                       "496": "00095488_496_bcma_c"},            # obs["region"] -> per-slide file stem
        resolvi_suffix=".qc_minimal_common_v1.resolvi.h5ad",
        map=ROOT / "cache/mouse_xenium/geneformer.pt",
        mono_parent="Monocyte",
        classical=["Ly6c2", "Ccr2", "Sell", "Cd14", "Fn1", "Chil3", "Plac8", "Ms4a4c", "Vcan", "F13a1"],
        other=["Cx3cr1", "Spn", "Ace", "Nr4a1", "Itgal", "Treml4", "Adgre1", "C1qa", "C1qb", "C1qc", "Mrc1", "Cd163",
               "Vcam1", "Cd209a", "Flt3", "Xcr1", "Siglech", "H2-Ab1", "Cd74", "Eno3", "Pparg"],
    ),
    # Human spleen, Xenium Prime 5K (Thayer et al. 2026, GSE326743): 7 donors, author 4-level cell types
    # (notebooks/v3/build_spleen_xe5k.py). Red pulp macrophages with >= 100 transcripts, <= 60k sampled evenly over donors.
    "spleen": dict(
        h5ad=ROOT / "Data/spleen_xe5k.h5ad",
        map=ROOT / "cache/spleen_xe5k/geneformer.pt",
        mono_parent="Red pulp macrophages",
        subsplit=False,
        min_counts=100,          # modelled cells only: >= 100 raw transcripts (donor medians are 54-211)
        max_cells=60_000,
        min_classical=MIN_CLASSICAL,
    ),
}


def cache_of(dataset, counts):
    return ROOT / f"cache/{dataset}{'' if counts == 'resolvi' else '_' + counts}_st"


def load_all(cfg):
    adata = ad.read_h5ad(cfg["h5ad"])
    adata.X = sp.csr_matrix(adata.layers["counts"]).astype(np.float32)
    if cfg.get("drop_types"):
        adata = adata[~adata.obs["cell_type"].astype(str).isin(cfg["drop_types"])].copy()
        adata.obs["cell_type"] = adata.obs["cell_type"].astype(str).astype("category")
    adata.obs["sample"] = adata.obs["sample"].astype(str).astype("category")
    adata.obs = adata.obs.drop(columns=[c for c in adata.obs if c.startswith("_scvi")])
    for k in [k for k in adata.obsm if k != "spatial"]:
        del adata.obsm[k]
    for k in [k for k in adata.uns if k.startswith("_scvi")]:
        del adata.uns[k]
    return adata


def step_resolvi_from_slides(dataset, chunk=20_000, seed=0):
    """Corrected integer counts from an existing dense resolVI rate layer (Poisson draw, same as `step_resolvi`)."""
    import h5py

    cfg = DATASETS[dataset]
    out = ROOT / f"cache/{dataset}_st/resolvi"
    out.mkdir(parents=True, exist_ok=True)
    adata = load_all(cfg)
    rng = np.random.default_rng(seed)
    blocks, order, lib_rate = [], [], []
    region = adata.obs["region"].astype(str).to_numpy()
    for reg, slide in cfg["resolvi_stems"].items():
        rows_ad = np.flatnonzero(region == reg)
        assert len(rows_ad), reg
        with h5py.File(cfg["resolvi_slides"] / f"{slide}{cfg['resolvi_suffix']}", "r") as f:
            v = f["var"]
            genes = [g.decode() for g in v[v.attrs["_index"]][:]]
            assert genes == list(adata.var_names), f"{slide}: gene order differs"
            cid = f["obs"]["cell_id"]
            cid = cid[:] if isinstance(cid, h5py.Dataset) else cid["categories"][:][cid["codes"][:]]
            pos = pd.Series(np.arange(len(cid)), index=[c.decode() for c in cid])
            assert pos.index.is_unique
            src = pos.reindex(adata.obs["cell_id"].astype(str).to_numpy()[rows_ad]).to_numpy()
            assert not np.isnan(src).any(), f"{slide}: cells missing from the resolVI file"
            src = src.astype(np.int64)
            o = np.argsort(src)
            layer = f["layers"]["resolvi_corrected"]
            for s0 in range(0, len(o), chunk):
                sel = o[s0:s0 + chunk]
                rate = np.asarray(layer[src[sel]], np.float64)
                assert np.isfinite(rate).all() and (rate >= 0).all()
                blocks.append(sp.csr_matrix(rng.poisson(rate).astype(np.float32)))
                order.append(rows_ad[sel])
                lib_rate.append(rate.sum(1))
                L.log(f"resolVI corrected {slide}: {min(s0 + chunk, len(o))}/{len(o)}")
    order = np.concatenate(order)
    inv = np.argsort(order)
    assert np.array_equal(order[inv], np.arange(adata.n_obs))
    Xc = sp.vstack(blocks, format="csr")[inv]
    sp.save_npz(out / "corrected_counts.npz", Xc)
    pd.DataFrame({"lib_obs": np.asarray(adata.X.sum(1)).ravel(), "lib_rate": np.concatenate(lib_rate)[inv],
                  "lib_corrected": np.asarray(Xc.sum(1)).ravel()}, index=adata.obs_names).to_parquet(
        out / "libsizes.parquet")
    pd.Series(adata.obs_names).to_csv(out / "obs_names.csv", index=False)
    L.log(f"resolVI: wrote {out / 'corrected_counts.npz'} (nnz {Xc.nnz / np.prod(Xc.shape):.3f} vs "
          f"{adata.X.nnz / np.prod(adata.X.shape):.3f} raw)")


# ---------------------------------------------------------------------- #
# resolVI
# ---------------------------------------------------------------------- #
def step_resolvi(dataset, max_epochs, chunk=50_000, num_samples=10, seed=0):
    from scvi.external import RESOLVI

    cfg = DATASETS[dataset]
    out = ROOT / f"cache/{dataset}_st/resolvi"
    out.mkdir(parents=True, exist_ok=True)
    adata = load_all(cfg)
    del adata.layers["counts"]
    adata.obsm["X_spatial"] = np.asarray(adata.obsm["spatial"], np.float32)
    scvi.settings.seed = seed
    RESOLVI.setup_anndata(adata, layer=None, batch_key="sample", prepare_data_kwargs=dict(spatial_rep="X_spatial"))
    mdir = out / "model"
    if mdir.exists():
        model = RESOLVI.load(str(mdir), adata=adata)
        L.log(f"resolVI: loaded {mdir}")
    else:
        model = RESOLVI(adata, semisupervised=False)
        import time
        t0 = time.time()
        model.train(max_epochs=max_epochs, batch_size=512)
        L.log(f"resolVI: {max_epochs} epochs on {adata.n_obs} cells in {(time.time() - t0) / 60:.0f} min")
        L._atomic_save(model, mdir)
    rng = np.random.default_rng(seed)
    blocks, lib_obs, lib_cor = [], [], []
    for s in range(0, adata.n_obs, chunk):
        idx = np.arange(s, min(s + chunk, adata.n_obs))
        res = model.sample_posterior(model=model.module.model_corrected, indices=idx, num_samples=num_samples,
                                     return_sites=["px_rate"], summary_fun={"post_sample_q50": np.median},
                                     batch_size=1000)
        rate = np.asarray(res["post_sample_q50"]["px_rate"], np.float64)
        assert rate.shape == (len(idx), adata.n_vars) and np.isfinite(rate).all()
        blocks.append(sp.csr_matrix(rng.poisson(rate).astype(np.float32)))
        lib_obs.append(np.asarray(adata.X[idx].sum(1)).ravel())
        lib_cor.append(rate.sum(1))
        L.log(f"resolVI corrected: {idx[-1] + 1}/{adata.n_obs}")
    Xc = sp.vstack(blocks, format="csr")
    sp.save_npz(out / "corrected_counts.npz", Xc)
    pd.DataFrame({"lib_obs": np.concatenate(lib_obs), "lib_rate": np.concatenate(lib_cor),
                  "lib_corrected": np.asarray(Xc.sum(1)).ravel()}, index=adata.obs_names).to_parquet(
        out / "libsizes.parquet")
    pd.Series(adata.obs_names).to_csv(out / "obs_names.csv", index=False)
    L.log(f"resolVI: wrote {out / 'corrected_counts.npz'} (nnz {Xc.nnz / np.prod(Xc.shape):.3f} vs "
          f"{adata.X.nnz / np.prod(adata.X.shape):.3f} raw)")


# ---------------------------------------------------------------------- #
# prep
# ---------------------------------------------------------------------- #
def transfer_labels(adata, labels_from, k=15):
    """kNN label transfer in the stage-1 latent from the annotated cells to the rest."""
    from sklearn.neighbors import KNeighborsClassifier

    ref = ad.read_h5ad(labels_from, backed="r").obs["cell_type"].astype(str)
    lab = ref.reindex(adata.obs_names)
    known = lab.notna().to_numpy()
    assert known.sum() > 0.9 * len(ref), f"only {known.sum()} of {len(ref)} labelled cells found"
    Z = adata.obsm["X_scVI"]
    clf = KNeighborsClassifier(n_neighbors=k, n_jobs=4).fit(Z[known], lab[known].to_numpy())
    # held-out accuracy on a slice of the labelled cells (the classifier excludes nothing, so k+1 and drop self)
    rng = np.random.default_rng(0)
    chk = rng.choice(np.flatnonzero(known), 20_000, replace=False)
    nb = clf.kneighbors(Z[chk], n_neighbors=k + 1, return_distance=False)[:, 1:]
    y = lab[known].to_numpy()
    vote = pd.DataFrame(y[nb]).mode(axis=1)[0].to_numpy()
    acc = float((vote == lab.to_numpy()[chk]).mean())
    out = lab.to_numpy().copy()
    out[~known] = clf.predict(Z[~known])
    adata.obs["cell_type"] = pd.Categorical(out)
    adata.obs["label_source"] = np.where(known, "annotated", "knn_transfer")
    L.log(f"labels: {known.sum()} annotated, {(~known).sum()} transferred; leave-one-out kNN accuracy {acc:.3f}")
    return acc


def split_classical(adata, cfg, raw_X, out: Path, resolution=1.0):
    """Leiden within the monocyte parent type in the stage-1 latent; keep clusters scoring classical > other."""
    m = (adata.obs["cell_type"] == cfg["mono_parent"]).to_numpy()
    sub = ad.AnnData(X=raw_X[m].copy(), obs=adata.obs[m][["sample"]].copy(), var=adata.var[[]].copy())
    sub.obsm["X_scVI"] = adata.obsm["X_scVI"][m]
    sc.pp.neighbors(sub, use_rep="X_scVI", n_neighbors=15)
    sc.tl.leiden(sub, resolution=resolution, key_added="mono_leiden", flavor="igraph", n_iterations=2,
                 random_state=0)
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    cl = [g for g in cfg["classical"] if g in sub.var_names]
    ot = [g for g in cfg["other"] if g in sub.var_names]
    expr = pd.DataFrame(sub[:, cl + ot].X.toarray(), columns=cl + ot, index=sub.obs_names)
    mean = expr.groupby(sub.obs["mono_leiden"].to_numpy()).mean()
    z = (mean - expr.mean()) / expr.std().clip(lower=1e-6)
    tab = mean.copy()
    tab.insert(0, "n_cells", sub.obs["mono_leiden"].value_counts().reindex(tab.index))
    tab.insert(1, "score_classical", z[cl].mean(1))
    tab.insert(2, "score_other", z[ot].mean(1))
    tab.insert(3, "classical", tab["score_classical"] > tab["score_other"])
    tab.to_csv(out / "mono_subsplit.csv")
    keep = sub.obs["mono_leiden"].map(tab["classical"]).to_numpy(bool)
    subtype = np.full(adata.n_obs, "", dtype=object)
    subtype[np.flatnonzero(m)] = np.where(keep, "classical", "other")
    adata.obs["mono_subtype"] = pd.Categorical(subtype)
    adata.obs["mono_leiden"] = ""
    adata.obs.loc[adata.obs_names[m], "mono_leiden"] = sub.obs["mono_leiden"].astype(str).to_numpy()
    L.log(f"classical monocytes: {keep.sum()} of {m.sum()} {cfg['mono_parent']} cells "
          f"(markers used: classical {cl}; other {ot})\n{tab.iloc[:, :4].round(2).to_string()}")
    return (adata.obs["mono_subtype"] == "classical").to_numpy()


def type_profiles(raw_X, cell_type, var_names, out: Path):
    """Mean CP10k (raw counts) of every gene in every cell type -> prep/type_profiles.parquet (spillover audit)."""
    lib = np.asarray(raw_X.sum(1)).ravel()
    lib[lib == 0] = 1.0
    Xn = sp.diags(1e4 / lib) @ raw_X
    cats = pd.Categorical(cell_type)
    Y = sp.csr_matrix((np.ones(len(cats)), (cats.codes, np.arange(len(cats)))), shape=(len(cats.categories), len(cats)))
    prof = np.asarray((Y @ Xn).todense()) / np.asarray(Y.sum(1))
    pd.DataFrame(prof.T, index=list(var_names), columns=[str(c) for c in cats.categories]).to_parquet(
        out / "type_profiles.parquet")


def step_profiles(dataset, counts):
    cfg = DATASETS[dataset]
    out = cache_of(dataset, counts) / "prep"
    obs = pd.read_parquet(out / "obs_all.parquet")
    adata = load_all(cfg)
    adata = adata[obs.index]
    type_profiles(sp.csr_matrix(adata.X), obs["cell_type"].astype(str).to_numpy(), adata.var_names, out)
    L.log(f"wrote {out / 'type_profiles.parquet'}")


def _write_atomic(adata, path: Path):
    import os

    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    adata.write_h5ad(tmp, compression="gzip")
    tmp.rename(path)


def step_nbr(dataset, counts):
    """Add ``layers["nbr_expr"]`` to ``prep/sub.h5ad``: raw counts pooled over each cell's spatial neighbours (the
    k-NN of the niche targets) that are NOT of the model's own parent type. This is scVIVA's "N1" group per cell."""
    from scvi.external.scviva._model import get_niche_indexes

    cfg = DATASETS[dataset]
    out = cache_of(dataset, counts) / "prep"
    obs = pd.read_parquet(out / "obs_all.parquet")
    adata = load_all(cfg)
    adata = adata[obs.index].copy()
    get_niche_indexes(adata=adata, sample_key="sample", niche_indexes_key="_ix", cell_coordinates_key="spatial",
                      k_nn=L.K_NN, niche_distances_key="_d")
    idx = np.asarray(adata.obsm["_ix"]).astype(np.int64)
    ct = obs["cell_type"].astype(str).to_numpy()
    sub = ad.read_h5ad(out / "sub.h5ad")
    rows = adata.obs_names.get_indexer(sub.obs_names)
    assert (rows >= 0).all()
    nb = idx[rows]
    other = ct[nb] != cfg["mono_parent"]
    A = sp.csr_matrix((other.ravel().astype(np.float32), (np.repeat(np.arange(len(rows)), L.K_NN), nb.ravel())),
                      shape=(len(rows), adata.n_obs))
    A.eliminate_zeros()
    cols = adata.var_names.get_indexer(sub.var_names)
    sub.layers["nbr_expr"] = sp.csr_matrix(A @ adata.X.tocsr()[:, cols]).astype(np.float32)
    sub.obs["n_other_nbrs"] = other.sum(1)
    # the composition of the same k-NN must equal the stored niche target
    comp = sub.obsm["niche_composition"]
    own_frac = 1.0 - other.mean(1)
    assert np.allclose(own_frac, comp[cfg["mono_parent"]].to_numpy(), atol=1e-5), "k-NN differs from the niche targets"
    _write_atomic(sub, out / "sub.h5ad")
    L.log(f"{dataset}/{counts}: nbr_expr added; other-type neighbours per cell mean {other.sum(1).mean():.1f}, "
          f"cells with none {(other.sum(1) == 0).mean():.3f}")


def step_prep(dataset, counts, s1_epochs, force):
    cfg = DATASETS[dataset]
    cache = cache_of(dataset, counts)
    out = cache / "prep"
    out.mkdir(parents=True, exist_ok=True)
    adata = load_all(cfg)
    raw_X = adata.X.copy()
    if counts == "resolvi":
        rdir = ROOT / f"cache/{dataset}_st/resolvi"
        names = pd.read_csv(rdir / "obs_names.csv").iloc[:, 0].to_numpy()
        assert np.array_equal(names, adata.obs_names.to_numpy())
        adata.X = sp.load_npz(rdir / "corrected_counts.npz").astype(np.float32)
    del adata.layers["counts"]
    keep = np.asarray(adata.X.sum(1)).ravel() > 0
    if not keep.all():
        L.log(f"dropping {(~keep).sum()} cells with no {counts} counts")
        adata, raw_X = adata[keep].copy(), raw_X[keep]

    L.stage1_scvi(adata, cache / "stage1_scvi", max_epochs=s1_epochs, force=force)
    done = out / "obs_all.parquet"
    prev = pd.read_parquet(done) if done.exists() and not force else None
    if prev is not None:
        # rebuild of an existing prep: keep its labels and its classical subset (trained runs are indexed by them)
        assert prev.index.equals(adata.obs_names)
        adata.obs["cell_type"] = prev["cell_type"].astype(str).to_numpy()
        L.log(f"reusing labels and classical subset of {done}")
    elif "labels_from" in cfg:
        acc = transfer_labels(adata, cfg["labels_from"])
        assert acc > 0.85, f"label transfer accuracy {acc:.3f} too low to trust"
    adata.obs["cell_type"] = adata.obs["cell_type"].astype("category")
    L.niche_targets(adata)
    type_profiles(raw_X, adata.obs["cell_type"].astype(str).to_numpy(), adata.var_names, out)
    raw_obs = cache_of(dataset, "raw") / "prep/obs_all.parquet"
    if prev is not None:
        adata.obs["mono_subtype"] = pd.Categorical(prev["mono_subtype"].astype(str).to_numpy())
        classical = (adata.obs["mono_subtype"] == "classical").to_numpy()
    elif counts != "raw" and raw_obs.exists():
        # same cells as the raw-counts twin, so the two variants differ only in the counts
        st = pd.read_parquet(raw_obs)["mono_subtype"].astype(str).reindex(adata.obs_names)
        adata.obs["mono_subtype"] = pd.Categorical(st.fillna("").to_numpy())
        classical = (adata.obs["mono_subtype"] == "classical").to_numpy()
        L.log(f"classical monocytes: {classical.sum()} (subset of the raw-counts twin, {raw_obs})")
    elif cfg.get("subsplit", True) is False:
        classical = (adata.obs["cell_type"].astype(str) == cfg["mono_parent"]).to_numpy()
        n_all = int(classical.sum())
        if cfg.get("min_counts"):
            classical &= np.asarray(raw_X.sum(1)).ravel() >= cfg["min_counts"]
            L.log(f"{classical.sum()} of {n_all} {cfg['mono_parent']} cells have >= {cfg['min_counts']} raw counts")
        if cfg.get("max_cells") and n_all > cfg["max_cells"]:
            rng = np.random.default_rng(0)
            samp = adata.obs["sample"].astype(str).to_numpy()
            per = cfg["max_cells"] // len(np.unique(samp[classical]))
            keep = np.concatenate([rng.choice(ix, min(per, len(ix)), replace=False)
                                   for ix in (np.flatnonzero(classical & (samp == u)) for u in np.unique(samp))
                                   if len(ix)])
            classical = np.zeros(adata.n_obs, bool)
            classical[keep] = True
        adata.obs["mono_subtype"] = pd.Categorical(np.where(classical, "classical", ""))
        L.log(f"no sub-split: {classical.sum()} of {n_all} {cfg['mono_parent']} cells")
    else:
        classical = split_classical(adata, cfg, raw_X, out)
    adata.obs.drop(columns=["_scvi_batch", "_scvi_labels"], errors="ignore").to_parquet(out / "obs_all.parquet")
    np.save(out / "X_scVI_all.npy", adata.obsm["X_scVI"])
    if classical.sum() < cfg.get("min_classical", 0):
        raise SystemExit(f"GATE FAILED: {classical.sum()} classical monocytes < {cfg["min_classical"]}")

    sm = torch.load(cfg["map"], weights_only=False)
    if torch.is_tensor(sm):
        full = ad.read_h5ad(cfg["h5ad"], backed="r").var_names
        assert sm.shape[0] == len(full), (sm.shape, len(full))
        sm = {"map": sm, "genes": list(full)}
    row = {g: i for i, g in enumerate(sm["genes"])}
    S = sm["map"][[row[g] for g in adata.var_names]].float()
    covered = (S.norm(dim=1) > 0).numpy()
    sub = L.subset_type(adata, classical)
    sub.layers["raw"] = raw_X[classical]
    sub = sub[:, covered].copy()
    sub.obs["cell_type"] = pd.Categorical(sub.obs["cell_type"].astype(str),
                                          categories=adata.obs["cell_type"].cat.categories)
    nz = np.asarray(sub.X.sum(1)).ravel() > 0
    sub = sub[nz].copy()
    sub.obs["cell_type"] = pd.Categorical(sub.obs["cell_type"].astype(str),
                                          categories=adata.obs["cell_type"].cat.categories)
    for k in list(sub.uns):
        if k.startswith("_scvi"):
            del sub.uns[k]
    sub.obs = sub.obs.drop(columns=["_scvi_batch", "_scvi_labels"], errors="ignore")
    _write_atomic(sub, out / "sub.h5ad")
    torch.save({"map": S[torch.as_tensor(covered)], "genes": list(sub.var_names)}, out / "semantic_map.pt")
    comp = sub.obsm["niche_composition"]
    L.log(f"wrote {out / 'sub.h5ad'}: {sub.n_obs} classical monocytes x {sub.n_vars} genes "
          f"({(~covered).sum()} genes without an embedding dropped), {sub.obs['sample'].nunique()} samples\n"
          f"mean niche composition:\n{comp.mean().round(3).to_string()}\n"
          f"cells per sample:\n{sub.obs['sample'].value_counts().to_string()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--step", required=True, choices=["resolvi", "prep", "profiles", "nbr"])
    p.add_argument("--counts", default="resolvi", choices=["resolvi", "raw"])
    p.add_argument("--resolvi-epochs", type=int, default=20)
    p.add_argument("--s1-epochs", type=int, default=60)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.step == "resolvi" and "resolvi_slides" in DATASETS[a.dataset]:
        step_resolvi_from_slides(a.dataset)
    elif a.step == "resolvi":
        step_resolvi(a.dataset, a.resolvi_epochs)
    elif a.step == "nbr":
        step_nbr(a.dataset, a.counts)
    elif a.step == "profiles":
        step_profiles(a.dataset, a.counts)
    else:
        step_prep(a.dataset, a.counts, a.s1_epochs, a.force)
