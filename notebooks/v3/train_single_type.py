"""Single-cell-type SemanticSCVIVA runs (docs/V3_TRACKING.md).

    python notebooks/v3/train_single_type.py --smoke                       # tiny end-to-end gate (minutes)
    python notebooks/v3/train_single_type.py --dataset mouse_bm --arm A1 --seed 0

``--dataset`` reads ``cache/<dataset>_st/prep/sub.h5ad`` written by ``prep_single_type.py`` (one cell type, niche
targets from all cells) and ``prep/semantic_map.pt``. Models go to ``cache/<dataset>_st/<arm>/s<seed>/{pre,post}``.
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
import scipy.sparse as sp
import torch

import st_lib as L


def smoke():
    """4 types x 12000 cells x 600 genes, target type = Monocyte, K=6, every arm for 3+2 epochs, save/load."""
    from scvi.external.scviva._module import nicheVAE
    from scvi.external.scviva._components import DirichletDecoder, NicheDecoder

    adata = ad.read_h5ad(L.ROOT / "Data/mouse_xenium_bcma_annotated.h5ad")
    adata = adata[adata.obs["cell_type"].astype(str) != "Unassigned", adata.var["gf_mapped"].to_numpy(bool)].copy()
    adata = adata[np.asarray(adata.layers["counts"].sum(1)).ravel() > 0].copy()
    obj = torch.load(L.ROOT / "cache/mouse_xenium/geneformer.pt", weights_only=False)
    row = {g: i for i, g in enumerate(obj["genes"])}
    sm_full = obj["map"][[row[g] for g in adata.var_names]].float()
    rng = np.random.default_rng(0)
    types = ["Monocyte", "Neutrophil", "Plasma", "Erythroid"]
    adata = adata[adata.obs["cell_type"].isin(types)]
    # one contiguous sample so the k-NN niches are real
    s = adata.obs["sample"].value_counts().index[0]
    adata = adata[adata.obs["sample"] == s]
    xy = adata.obsm["spatial"]
    c = np.median(xy, 0)
    near = np.argsort(((xy - c) ** 2).sum(1))[:12000]
    gidx = np.sort(rng.choice(adata.n_vars, 600, replace=False))
    adata = adata[np.sort(near), gidx].copy()
    adata.obs["sample"] = np.where(adata.obsm["spatial"][:, 0] > np.median(adata.obsm["spatial"][:, 0]), "a", "b")
    for k in ("cell_type", "sample"):
        adata.obs[k] = adata.obs[k].astype("category").cat.remove_unused_categories()
    adata.X = adata.layers["counts"].copy()
    sm = sm_full[torch.as_tensor(gidx)]
    cache = L.ROOT / "cache/_st_smoke"

    L.stage1_scvi(adata, cache / "stage1_scvi", max_epochs=3, force=True)
    L.niche_targets(adata)
    mono = (adata.obs["cell_type"] == "Monocyte").to_numpy()
    ix = np.asarray(adata.obsm["niche_indexes"]).astype(np.int64)[mono]
    other = (adata.obs["cell_type"].astype(str).to_numpy()[ix] != "Monocyte").astype(np.float32)
    A = sp.csr_matrix((other.ravel(), (np.repeat(np.arange(ix.shape[0]), ix.shape[1]), ix.ravel())),
                      shape=(ix.shape[0], adata.n_obs))
    sub = L.subset_type(adata, mono)
    sub.layers["nbr_expr"] = sp.csr_matrix(A @ sp.csr_matrix(adata.X)).astype(np.float32)
    L.log(f"smoke: {adata.n_obs} cells, {sub.n_obs} monocytes x {sub.n_vars} genes")
    # targets of a monocyte row are the all-cell targets (subsetting does not touch them)
    for k in ("niche_composition", "niche_activation"):
        assert np.array_equal(np.asarray(sub.obsm[k]), np.asarray(adata.obsm[k])[mono])

    ov = dict(pre_epochs=3, pre_kl=2, post_epochs=2, batch_size=128)
    rows = []
    for arm in L.ARMS:
        pre, post = L.fit_arm(sub, sm, arm, cache, K=6, seed=0, force=True, overrides=ov)
        mod = post.module
        assert type(mod.niche_decoder) is NicheDecoder and type(mod.composition_decoder) is DirichletDecoder
        assert isinstance(mod, nicheVAE)
        if arm in ("S1", "S3", "S4", "S5"):
            rho = post.get_admixture(sub)
            assert rho.between(0, 0.5).all() and rho.mean() > 0, "admixture fraction out of range"
            L.log(f"smoke {arm}: rho mean {rho.mean():.4f}")
        if arm in ("S2", "S3", "S5"):
            fm = L.local_marker_mask(sub)
            assert post.get_programs().to_numpy()[fm].sum(0).max() < 1e-6, "masked genes carry program mass"
        hist = pd.read_csv(cache / arm / "s0/history_post.csv")
        assert np.isfinite(hist.filter(like="loss").to_numpy()).all(), f"{arm}: non-finite loss"
        if arm != "A7":
            B = post.get_programs()
            assert np.allclose(B.sum(0), 1.0, atol=1e-4) and (B.to_numpy() >= 0).all()
            # the pre twin's programs moved from the warm start only through training
            assert post.get_latent_representation(sub, activity=True).shape == (sub.n_obs, 6)
        a = post.predict_neighborhood(sub)
        e = post.predict_niche_activation(sub)
        assert a.shape == (sub.n_obs, len(types)) and e.shape[:2] == (sub.n_obs, len(types))
        reloaded = type(post).load(str(cache / arm / "s0/post"), adata=sub)
        z0, z1 = post.get_latent_representation(sub), reloaded.get_latent_representation(sub)
        assert np.allclose(z0, z1, atol=1e-4), f"{arm}: reload changed the latent"
        ev = L.eval_table(post, sub)
        rows.append(dict(arm=arm, **ev.to_dict()))
        L.log(f"smoke {arm}: OK  {ev.round(3).to_dict()}")
    # heads have the same parameter shapes as upstream scVIVA on the same data
    ref = {k: tuple(v.shape) for k, v in L.fit_arm(sub, sm, "A7", cache, K=6)[1].module.state_dict().items()
           if k.startswith(("niche_decoder.", "composition_decoder."))}
    st = {k: tuple(v.shape) for k, v in L.fit_arm(sub, sm, "A1", cache, K=6)[1].module.state_dict().items()
          if k.startswith(("niche_decoder.", "composition_decoder."))}
    assert ref == st, "spatial heads differ from upstream scVIVA"
    print(pd.DataFrame(rows).to_string(index=False))
    pre, post = L.fit_arm(sub, sm, "A2", cache, K=5, seed=0, force=True, tag="t",
                          overrides=dict(ov, joint=True, decor_weight=50.0, residual_max=2.0))
    assert post.module.n_programs == 5 and (cache / "A2__t/s0/post").exists()
    L.log("SMOKE PASSED")


def run(dataset, arm, seed, K, spatial_weight, force, overrides=None, tag=None):
    prep = L.ROOT / f"cache/{dataset}_st/prep"
    sub = ad.read_h5ad(prep / "sub.h5ad")
    sm = torch.load(prep / "semantic_map.pt", weights_only=False)
    assert list(sm["genes"]) == list(sub.var_names)
    pre, post = L.fit_arm(sub, sm["map"], arm, L.ROOT / f"cache/{dataset}_st", K=K, seed=seed,
                          spatial_weight=spatial_weight, force=force, overrides=overrides, tag=tag)
    out = L.run_dir(L.ROOT / f"cache/{dataset}_st", arm, seed, tag)
    for name, m in (("pre", pre), ("post", post)):
        L.programs(m).to_parquet(out / f"programs_{name}.parquet")
        act = arm != "A7"
        z = m.get_latent_representation(sub, activity=True) if act else m.get_latent_representation(sub)
        pd.DataFrame(z, index=sub.obs_names, columns=[f"P{k}" for k in range(z.shape[1])]).to_parquet(
            out / f"activity_{name}.parquet")
        L.eval_table(m, sub).to_frame("val").to_csv(out / f"eval_{name}.csv")
        if getattr(m.module, "admixture", False):
            m.get_admixture(sub).to_frame().to_parquet(out / f"rho_{name}.parquet")
    L.log(f"{dataset}/{arm}/s{seed} done -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dataset")
    p.add_argument("--arm", choices=list(L.ARMS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--K", type=int, default=10)
    p.add_argument("--spatial-weight", type=float, default=10.0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--set", nargs="*", default=[], help="overrides key=value (see st_lib.fit_arm)")
    p.add_argument("--tag", default=None, help="variant name: cache dir <arm>__<tag>")
    a = p.parse_args()
    if a.smoke:
        smoke()
    else:
        run(a.dataset, a.arm, a.seed, a.K, a.spatial_weight, a.force, L.parse_overrides(a.set), a.tag)
