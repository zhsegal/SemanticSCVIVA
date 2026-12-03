"""Non-spatial factor baselines on the single-type cells (docs/V3_TRACKING.md, V3.1).

    python notebooks/v3/baselines_single_type.py --dataset human_bm --method cnmf --seed 0 [--K 10]

Methods: ``cnmf`` (consensus NMF, all genes), ``ldvae`` (non-negative LinearSCVI, batch = sample).
Writes ``cache/<dataset>_st/<B1_cnmf|B2_ldvae>/s<seed>/{programs_post,activity_post}.parquet`` in the layout of
``train_single_type.py`` (programs: genes x K, columns sum to 1), so ``bench_single_type.py`` and
``judge_single_type.py`` read them unchanged.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
sys.path.insert(0, str(ROOT / "scvi-tools-neural-nmf" / "notebooks"))

import anndata as ad
import numpy as np
import pandas as pd

NAMES = {"cnmf": "B1_cnmf", "ldvae": "B2_ldvae"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def run_cnmf(sub, K, seed, work):
    from train_cnmf import train_cnmf_model

    w = train_cnmf_model(sub, n_factors=K, output_dir=str(work), name=f"cnmf_k{K}_s{seed}", n_iter=20, seed=seed,
                         loadings="tpm")
    return w.get_loadings().reindex(sub.var_names).fillna(0.0).to_numpy(), np.asarray(w.get_latent_representation())


def run_ldvae(sub, K, seed, work):
    import scvi
    from benchmark_helpers import train_or_load_nonneg_ldvae

    scvi.settings.seed = seed
    m = train_or_load_nonneg_ldvae(sub, cache_dir=str(work / "model"), force_train=True, max_epochs=250,
                                   batch_key="sample", n_epochs_kl_warmup=0, n_hidden=128, n_latent=K, n_layers=1,
                                   dropout_rate=0.1)
    return m.get_loadings().to_numpy(), m.get_latent_representation(sub)


def main(dataset, method, seed, K):
    root = ROOT / f"cache/{dataset}_st"
    sub = ad.read_h5ad(root / "prep/sub.h5ad")
    out = root / NAMES[method] / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    W, H = (run_cnmf if method == "cnmf" else run_ldvae)(sub, K, seed, out)
    W = np.asarray(W, np.float64)
    if W.shape[0] != sub.n_vars:
        W = W.T
    assert W.shape == (sub.n_vars, K) and H.shape == (sub.n_obs, K), (W.shape, H.shape)
    W = np.clip(W, 0, None)
    cols = [f"P{k}" for k in range(K)]
    pd.DataFrame(W / W.sum(0, keepdims=True).clip(1e-12), index=sub.var_names, columns=cols).to_parquet(
        out / "programs_post.parquet")
    pd.DataFrame(np.asarray(H, np.float32), index=sub.obs_names, columns=cols).to_parquet(
        out / "activity_post.parquet")
    log(f"{dataset}/{method}/s{seed}: {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--method", required=True, choices=list(NAMES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--K", type=int, default=10)
    a = p.parse_args()
    main(a.dataset, a.method, a.seed, a.K)
