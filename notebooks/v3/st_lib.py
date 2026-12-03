"""Single-cell-type SemanticSCVIVA ("ST") -- shared pipeline pieces (docs/V3_TRACKING.md).

stage 1  plain scVI on ALL cell types            -> obsm["X_scVI"]
targets  alpha / eta on all cells                -> build_st_targets (categorical type order)
stage 2  one cell type: pre-spatial twin (spatial_weight=0), then post-spatial twin warm-started from it
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]            # .../SemanticSCVIVA
ROOT = REPO.parent                                    # .../zvise
sys.path.insert(0, str(ROOT / "scvi-tools-neural-nmf" / "notebooks"))

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

import scvi
from scvi.external import SCVIVA
from scvi.external.semantic_scviva._model_st import (
    ST_SETUP, SemanticSCVIVAst, build_st_targets, make_alpha_init)
from scvi.external.semantic_scviva._model_v2 import transform_embedding

K_NN = 20
SETUP = dict(labels_key="cell_type", sample_key="sample", batch_key="sample", **ST_SETUP)

_ADD = dict(decoder_kind="additive", residual_weight=1.0, min_eff_genes=25.0, width_weight=100.0, prior_mu_init=-3.0)
_ADD_DEC = dict(cos_clip=4.0, logit_scale_init=2.0, logit_scale_min=0.5, logit_scale_max=6.0)
_TRAIN = dict(pre_epochs=200, pre_kl=50, post_epochs=40, max_kl=0.3, batch_size=128, lr=1e-3)

#: decoder arms. `model` -> SemanticSCVIVAst kwargs; `alpha_init` -> make_alpha_init mode; `train` -> schedule
ARMS = {
    # v2_final (scRNA winner): additive, Geneformer whitened to 64 dims, residual +-1, k-means init, decor 20
    "A1": dict(model=dict(_ADD, embedding_transform="whiten", whiten_dim=64, decor_weight=20.0,
                          decoder_kwargs=dict(_ADD_DEC, residual_max=1.0)), alpha_init="kmeans_expr"),
    # v2 spatial recipe: abtt map, residual +-3, NMF-residual init, decor 200
    "A2": dict(model=dict(_ADD, embedding_transform="abtt", decor_weight=200.0,
                          decoder_kwargs=dict(_ADD_DEC, residual_max=3.0)), alpha_init="nmf_resid"),
    # semantic_v3-style structural log-linear decoder: raw map, fixed s=15, full KL from epoch 0
    "A3": dict(model=dict(decoder_kind="structural", embedding_transform=None, decor_weight=20.0),
               alpha_init="kmeans_expr", train=dict(pre_kl=0, max_kl=1.0)),
    # A1 on a row-shuffled map: is the embedding doing work?
    "A4": dict(parent="A1", shuffle_map=True),
    # rate-additive, free gene logits (no embedding)
    "A5": dict(model=dict(decoder_kind="free", min_eff_genes=25.0, width_weight=100.0, decor_weight=20.0,
                          prior_mu_init=-3.0), alpha_init=None),
    # plain scVIVA (MLP decoder) on the same cells: fit / niche-head reference, not interpretable
    "A7": dict(plain=True, train=dict(pre_kl=50, max_kl=1.0)),
    # spillover variants of A2 (docs/V3_TRACKING.md, V3.1): neighbour-expression admixture / local-marker mask
    "S1": dict(parent="A2", spill=dict(admixture=True, mask_programs=False)),
    "S2": dict(parent="A2", spill=dict(admixture=False, mask_programs=True)),
    "S3": dict(parent="A2", spill=dict(admixture=True, mask_programs=True)),
    "S4": dict(parent="A2", spill=dict(admixture=True, mask_programs=False, admixture_mode="fixed")),
    "S5": dict(parent="A2", spill=dict(admixture=True, mask_programs=True, admixture_mode="fixed")),
}
NBR_LAYER = "nbr_expr"
_DEC_KEYS = set(_ADD_DEC) | {"residual_max", "learn_scale", "free_uncovered"}
_SPILL_KEYS = {"admixture", "mask_programs", "nbr_ratio", "min_cp10k", "admixture_mode"}
for _k, _v in list(ARMS.items()):
    if "parent" in _v:
        ARMS[_k] = {**ARMS[_v["parent"]], **{a: b for a, b in _v.items() if a != "parent"}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def local_marker_mask(sub, ratio=2.0, min_cp10k=1.0):
    """scVIVA's local-marker rule at gene level, ``[G]`` bool, True = NOT a local marker of the modelled cells.

    A gene is foreign if its pooled CP10k in the cells' other-type spatial neighbours (N1, ``layers["nbr_expr"]``)
    is >= ``ratio`` x its CP10k in the cells themselves (C1, raw counts) and >= ``min_cp10k``.
    """
    raw = sub.layers["raw"] if "raw" in sub.layers else sub.X
    own = np.asarray(raw.sum(0)).ravel()
    nbr = np.asarray(sub.layers[NBR_LAYER].sum(0)).ravel()
    own, nbr = 1e4 * own / own.sum(), 1e4 * nbr / nbr.sum()
    return (nbr >= ratio * own) & (nbr >= min_cp10k)


def parse_overrides(pairs):
    """``["decor_weight=1000", "K=15"]`` -> dict with numbers / bools / None parsed."""
    out = {}
    for kv in pairs or []:
        k, v = kv.split("=", 1)
        out[k] = json.loads(v) if v.lower() not in ("none",) and v[:1] in "-0123456789tf[{" else (None if v.lower() == "none" else v)
    return out


def shuffled_map(sm, seed=0):
    """Permute embedding rows among covered genes (geometry intact, gene <-> vector correspondence destroyed)."""
    sm = torch.as_tensor(sm).float().clone()
    idx = torch.nonzero(sm.norm(dim=1) > 0, as_tuple=True)[0]
    sm[idx] = sm[idx[torch.randperm(idx.numel(), generator=torch.Generator().manual_seed(seed))]]
    return sm


def _atomic_save(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save(str(tmp), overwrite=True, save_anndata=False)
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


# ---------------------------------------------------------------------- #
# stage 1 + targets (all cells)
# ---------------------------------------------------------------------- #
def stage1_scvi(adata, cache: Path, *, max_epochs=100, n_latent=10, batch_size=1024, force=False, seed=0):
    """Plain scVI on all cell types (batch = sample); writes ``obsm["X_scVI"]``."""
    scvi.settings.seed = seed
    scvi.model.SCVI.setup_anndata(adata, batch_key="sample")
    if cache.exists() and not force:
        m = scvi.model.SCVI.load(str(cache), adata=adata)
        log(f"stage 1: loaded scVI from {cache}")
    else:
        m = scvi.model.SCVI(adata, n_latent=n_latent, n_layers=2, gene_likelihood="nb")
        t0 = time.time()
        m.train(max_epochs=max_epochs, batch_size=batch_size, check_val_every_n_epoch=5)
        log(f"stage 1: scVI trained in {(time.time() - t0) / 60:.1f} min")
        _atomic_save(m, cache)
    adata.obsm["X_scVI"] = m.get_latent_representation(batch_size=4096).astype(np.float32)
    return m


def niche_targets(adata):
    """alpha/eta targets on all cells; ``cell_type`` must already be the final categorical."""
    assert adata.obs["cell_type"].dtype.name == "category"
    t0 = time.time()
    build_st_targets(adata, labels_key="cell_type", sample_key="sample", k_nn=K_NN)
    comp = adata.obsm[ST_SETUP["niche_composition_key"]]
    assert list(comp.columns) == [str(c) for c in adata.obs["cell_type"].cat.categories]
    assert np.allclose(comp.to_numpy().sum(1), 1.0, atol=1e-5)
    log(f"niche targets on {adata.n_obs} cells x {comp.shape[1]} types: {time.time() - t0:.0f}s")


def subset_type(adata, mask):
    """Rows of one cell type, all label categories kept, niche-index fields dropped (they point at all-cell rows;
    upstream registers them but the loss never reads them, so they are replaced by placeholders)."""
    sub = adata[np.asarray(mask)].copy()
    # anndata drops unused categories on subsetting; the niche heads need every neighbour type
    sub.obs["cell_type"] = pd.Categorical(sub.obs["cell_type"].astype(str),
                                          categories=adata.obs["cell_type"].cat.categories)
    for k in (ST_SETUP["niche_indexes_key"], ST_SETUP["niche_distances_key"]):
        sub.obsm[k] = np.zeros((sub.n_obs, K_NN), np.float32 if "dist" in k else np.int64)
    return sub


# ---------------------------------------------------------------------- #
# stage 2 (one cell type)
# ---------------------------------------------------------------------- #
def _train(model, epochs, kl_warmup, max_kl, batch_size, lr, seed):
    scvi.settings.seed = seed                        # same seed => same train/validation split for the twins
    t0 = time.time()
    model.train(max_epochs=epochs, batch_size=batch_size, train_size=0.9, check_val_every_n_epoch=1,
                plan_kwargs=dict(lr=lr, n_epochs_kl_warmup=kl_warmup or None, max_kl_weight=max_kl))
    return (time.time() - t0) / 60


def _history(model) -> pd.DataFrame:
    h = {k: v.iloc[:, 0] for k, v in model.history.items()}
    return pd.DataFrame(h)


def run_dir(cache: Path, arm: str, seed: int, tag: str | None = None) -> Path:
    return cache / (arm if not tag else f"{arm}__{tag}") / f"s{seed}"


def fit_arm(sub, sm, arm: str, cache: Path, *, K=10, seed=0, spatial_weight=10.0, force=False, overrides=None,
            tag=None):
    """Train (or load) the pre- and post-spatial twins of one arm. Returns ``(pre, post)``.

    ``overrides``: training-schedule keys (``_TRAIN``), ``K``, ``spatial_weight``, ``joint`` (no pre twin: train
    the spatial model from scratch for ``pre_epochs``), decoder kwargs, spillover keys, or any other model kwarg.
    ``tag`` names the variant's cache directory (``<arm>__<tag>``).
    """
    cfg = ARMS[arm]
    ov = dict(overrides or {})
    K = int(ov.pop("K", K))
    spatial_weight = float(ov.pop("spatial_weight", spatial_weight))
    joint = bool(ov.pop("joint", False))
    tr = {**_TRAIN, **cfg.get("train", {}), **{k: ov.pop(k) for k in list(ov) if k in _TRAIN}}
    spill = {**cfg.get("spill", {}), **{k: ov.pop(k) for k in list(ov) if k in _SPILL_KEYS}}
    dec_ov = {k: ov.pop(k) for k in list(ov) if k in _DEC_KEYS}
    out = run_dir(cache, arm, seed, tag)
    plain = cfg.get("plain", False)
    cls = SCVIVA if plain else SemanticSCVIVAst
    use_nbr = bool(spill.get("admixture"))
    setup = dict(SETUP, nbr_layer=NBR_LAYER) if use_nbr else SETUP
    cls.setup_anndata(sub, **setup)
    if (out / "post").exists() and not force:
        pre = cls.load(str(out / "pre"), adata=sub)
        post = cls.load(str(out / "post"), adata=sub)
        log(f"{arm}/s{seed}: loaded from {out}")
        return pre, post

    def build(sw):
        if plain:
            return SCVIVA(sub, n_latent=K, n_layers=2, gene_likelihood="nb", spatial_weight=sw,
                          semisupervised=False, prior_mixture=False)
        return SemanticSCVIVAst(sub, semantic_map=smap, n_latent=K, spatial_weight=sw, alpha_init_centers=a0,
                                **mk)

    smap, a0, mk = None, None, {}
    if not plain:
        mk = {**cfg["model"], **ov}
        if dec_ov:
            mk["decoder_kwargs"] = {**mk.get("decoder_kwargs", {}), **dec_ov}
        if spill.get("admixture") or spill.get("mask_programs"):
            fm = local_marker_mask(sub, spill.get("nbr_ratio", 2.0), spill.get("min_cp10k", 1.0))
            log(f"{arm}: {int(fm.sum())} of {fm.size} genes fail the local-marker rule: "
                f"{', '.join(sub.var_names[fm][:25])} ...")
            mk.update(foreign_mask=torch.as_tensor(fm), admixture=bool(spill.get("admixture")),
                      admixture_mode=spill.get("admixture_mode", "learned"),
                      mask_programs=bool(spill.get("mask_programs")))
        if mk["decoder_kind"] != "free":
            smap = shuffled_map(sm, seed=seed) if cfg.get("shuffle_map") else sm
            S_t = transform_embedding(smap, mk.get("embedding_transform", "whiten"), mk.get("abtt_n", 3),
                                      mk.get("whiten_dim", 64))
            X = sub.X.tocsr() if sp.issparse(sub.X) else sp.csr_matrix(np.asarray(sub.X))
            a0 = make_alpha_init(X, S_t, K, cfg.get("alpha_init"), seed=seed)
    scvi.settings.seed = seed
    pre = build(spatial_weight if joint else 0.0)
    log(f"{arm}/s{seed} pre : {pre._model_summary_string.splitlines()[0]}")
    m_pre = _train(pre, tr["pre_epochs"], tr["pre_kl"], tr["max_kl"], tr["batch_size"], tr["lr"], seed)
    scvi.settings.seed = seed
    post = build(spatial_weight)
    if plain:
        post.module.load_state_dict(pre.module.state_dict())
    else:
        post.warm_start_from(pre)
    m_post = 0.0
    if joint:
        post = pre
    else:
        m_post = _train(post, tr["post_epochs"], 0, tr["max_kl"], tr["batch_size"], tr["lr"], seed)
    log(f"{arm}/s{seed}: pre {m_pre:.1f} min, post {m_post:.1f} min")
    for name, m in (("pre", pre), ("post", post)):
        _atomic_save(m, out / name)
        _history(m).to_csv(out / f"history_{name}.csv")
    (out / "config.json").write_text(json.dumps(
        dict(arm=arm, tag=tag, seed=seed, K=K, spatial_weight=spatial_weight, train=tr, joint=joint,
             overrides=overrides, spill=spill, cfg={k: v for k, v in cfg.items()}, n_cells=sub.n_obs, n_genes=sub.n_vars,
             minutes=dict(pre=m_pre, post=m_post)), indent=1, default=str))
    return pre, post


def _rec(x):
    """A LossOutput record is a tensor or a one-entry dict of tensors."""
    return next(iter(x.values())) if isinstance(x, dict) else x


def programs(model) -> pd.DataFrame:
    """genes x K program table for any arm (plain scVIVA has none)."""
    return model.get_programs() if hasattr(model, "get_programs") else pd.DataFrame(index=model.adata.var_names)


def eval_table(model, sub) -> pd.Series:
    """Validation-set mean NB / alpha / eta NLL at the posterior mean."""
    from scvi.external.scviva._module import nicheVAE

    val = np.asarray(model.validation_indices)
    mod = model.module
    rows = []
    with torch.inference_mode():
        for tensors in model._make_data_loader(adata=sub, indices=val, batch_size=1024):
            inf = mod.inference(**mod._get_inference_input(tensors))
            inf = {**inf, "z": inf["qz"].loc}
            gen = mod.generative(**mod._get_generative_input(tensors, inf))
            dev = inf["qz"].loc.device
            out = nicheVAE.loss(mod, {k: v.to(dev) for k, v in tensors.items()}, inf, gen, kl_weight=1.0)
            rows.append(torch.stack([_rec(out.reconstruction_loss), _rec(out.composition_loss),
                                     _rec(out.niche_loss)], 1).cpu())
    return pd.DataFrame(torch.cat(rows).numpy(), columns=["nll_x", "nll_alpha", "nll_eta"]).mean()
