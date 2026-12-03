"""Single-cell-type SemanticSCVIVA benchmark metrics (docs/V3_TRACKING.md). CPU only.

    python notebooks/v3/bench_single_type.py --dataset human_bm_raw

Reads every ``cache/<dataset>_st/<arm>/s<seed>/`` written by ``train_single_type.py`` and writes
``cache/<dataset>_st/bench/{metrics.csv, programs_long.parquet, niche_coupling.parquet, summary.csv}``.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.stats import hypergeom, rankdata

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
FORK_SETS = ROOT / "scvi-tools-neural-nmf/notebooks/gene_sets"
N_TOP = 30


def log(m):
    print(m, flush=True)


# ---------------------------------------------------------------------- #
# gene sets
# ---------------------------------------------------------------------- #
def load_libraries(symbols):
    """name -> {set name -> gene index array} on the model's gene universe (human symbols)."""
    s2i = {}
    for i, s in enumerate(symbols):
        s2i.setdefault(str(s).upper(), []).append(i)

    def read(path, keep=lambda n: True):
        out = {}
        for line in Path(path).read_text().splitlines():
            p = line.split("\t")
            if len(p) < 3 or not keep(p[0]):
                continue
            idx = sorted({i for g in p[2:] for i in s2i.get(g.upper(), [])})
            if len(idx) >= 5:
                out[p[0]] = np.asarray(idx)
        return out

    return {
        "hallmark": read(FORK_SETS / "lib1_immune.gmt", lambda n: n.startswith("HALLMARK_")),
        "immune": read(FORK_SETS / "lib1_immune.gmt", lambda n: not n.startswith("HALLMARK_")),
        "monocyte": read(FORK_SETS / "lib2_monocyte.gmt"),
        "bm": read(REPO / "notebooks/gene_sets/mm_bm.gmt"),
    }


def enrich(top_idx, sets, G):
    """Best set by hypergeometric p (BH across the library): (name, q, overlap)."""
    names = list(sets)
    ov = np.array([len(np.intersect1d(top_idx, sets[n])) for n in names])
    p = np.array([hypergeom.sf(o - 1, G, len(sets[n]), len(top_idx)) for o, n in zip(ov, names)])
    order = np.argsort(p)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    j = int(np.argmin(p))
    return names[j], float(min(q[j], 1.0)), int(ov[j])


def specificity(B):
    """Relevance of gene g to program k: ``beta_gk * log(beta_gk / mean_k beta_gk)`` (expressed AND specific)."""
    B = np.asarray(B, np.float64) + 1e-12
    return B * np.log(B / B.mean(1, keepdims=True))


# ---------------------------------------------------------------------- #
# per-run metrics
# ---------------------------------------------------------------------- #
def eta2(x, labels):
    codes = pd.factorize(labels)[0]
    gm = x.mean()
    ssb = sum(((x[codes == c].mean() - gm) ** 2) * (codes == c).sum() for c in np.unique(codes))
    sst = ((x - gm) ** 2).sum()
    return float(ssb / sst) if sst > 0 else np.nan


def _zrank(M):
    r = rankdata(M, axis=0)
    return (r - r.mean(0)) / (r.std(0) + 1e-12)


def spatial_order(xy, n_strips=None):
    """Boustrophedon order over x-strips: neighbours in the order are neighbours in space."""
    n = len(xy)
    n_strips = n_strips or max(2, int(np.sqrt(n) / 4))
    strip = np.minimum((rankdata(xy[:, 0]) - 1) * n_strips // n, n_strips - 1).astype(int)
    y = np.where(strip % 2 == 0, xy[:, 1], -xy[:, 1])
    return np.lexsort((y, strip))


def niche_coupling(H, comp, sample, types, xy=None, min_cells=100, n_perm=20, seed=0):
    """Per (program, neighbour type): Spearman(activity, observed neighbour fraction) within each sample.

    Null (``xy`` given): the composition rows are circularly shifted along a spatial ordering of the sample, which
    keeps the spatial autocorrelation of both variables and breaks their alignment; ``null95`` is the 95th
    percentile of the shifted |rho| for that sample and neighbour type.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for s in np.unique(sample):
        m = np.flatnonzero(sample == s)
        if len(m) < min_cells:
            continue
        a, c = _zrank(H[m]), _zrank(comp[m])
        R = a.T @ c / len(m)                                    # K x T
        null = np.full(R.shape[1], np.nan)
        if xy is not None:
            o = spatial_order(xy[m])
            ao, co = a[o], c[o]
            lo = max(1, len(m) // 10)
            Rn = [np.abs(ao.T @ np.roll(co, int(rng.integers(lo, len(m) - lo)), axis=0) / len(m))
                  for _ in range(n_perm)]
            null = np.quantile(np.concatenate(Rn, 0), 0.95, axis=0)
        present = (comp[m] > 0).mean(0) >= 0.02                 # neighbour type actually occurs in this sample
        for k in range(R.shape[0]):
            for t in range(R.shape[1]):
                if present[t]:
                    rows.append((s, k, types[t], float(R[k, t]), float(null[t]), len(m)))
    return pd.DataFrame(rows, columns=["sample", "program", "nbr_type", "rho", "null95", "n"])


def coupling_summary(df, thr=0.10, frac=0.8):
    """A (program, type) pair is coupled if the sign agrees in >= ``frac`` of samples and median |rho| >= thr;
    ``coupled_null`` additionally needs median |rho| above the median spatial-shift null."""
    if df.empty:
        return dict(n_coupled_pairs=0, n_coupled_programs=0, max_abs_median_rho=np.nan), pd.DataFrame()
    g = df.groupby(["program", "nbr_type"])
    s = pd.DataFrame({"median_rho": g["rho"].median(), "n_samples": g["rho"].size(),
                      "null95": g["null95"].median(),
                      "sign_agree": g["rho"].apply(lambda r: max((r > 0).mean(), (r < 0).mean()))}).reset_index()
    s["coupled"] = (s["median_rho"].abs() >= thr) & (s["sign_agree"] >= frac) & (s["n_samples"] >= 5)
    s["coupled_null"] = s["coupled"] & (s["median_rho"].abs() > s["null95"].fillna(0))
    return dict(n_coupled_pairs=int(s["coupled"].sum()),
                n_coupled_programs=int(s.loc[s["coupled"], "program"].nunique()),
                n_coupled_null=int(s["coupled_null"].sum()),
                max_abs_median_rho=float(s["median_rho"].abs().max())), s


def niche_probe(H, comp, sample, n_folds=5, lam=1.0):
    """Held-out-sample R2 of a ridge map activity -> neighbour composition (variance-weighted over types)."""
    samples = np.unique(sample)
    folds = np.array_split(samples[np.random.default_rng(0).permutation(len(samples))], min(n_folds, len(samples)))
    sse = sst = 0.0
    for f in folds:
        te = np.isin(sample, f)
        mu, sd = H[~te].mean(0), H[~te].std(0) + 1e-9
        A = np.c_[(H[~te] - mu) / sd, np.ones((~te).sum())]
        W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ comp[~te])
        pred = np.c_[(H[te] - mu) / sd, np.ones(te.sum())] @ W
        sse += ((comp[te] - pred) ** 2).sum()
        sst += ((comp[te] - comp[~te].mean(0)) ** 2).sum()
    return float(1.0 - sse / sst)


def nbr_tracking(h, score, sample, min_cells=100):
    """Median within-sample Spearman of a program's activity with its own top genes' expression in the cell's
    other-type neighbours: high = the program follows what the neighbours express (spillover signature)."""
    r = []
    for s in np.unique(sample):
        m = sample == s
        if m.sum() >= min_cells and score[m].std() > 0 and h[m].std() > 0:
            r.append(float(np.corrcoef(rankdata(h[m]), rankdata(score[m]))[0, 1]))
    return float(np.median(r)) if r else np.nan


def run_metrics(run: Path, stage, sub, libs, det, foreign, comp, types, xy, fm, nbr_n):
    out = {}
    ev = run / f"eval_{stage}.csv"
    if ev.exists():
        out.update(pd.read_csv(ev, index_col=0)["val"].to_dict())
    H = pd.read_parquet(run / f"activity_{stage}.parquet").to_numpy()
    sample = sub.obs["sample"].astype(str).to_numpy()
    e2 = np.array([eta2(H[:, k], sample) for k in range(H.shape[1])])
    out.update(eta2_sample_max=float(np.nanmax(e2)), eta2_sample_median=float(np.nanmedian(e2)))
    nc = niche_coupling(H, comp, sample, types, xy=xy)
    cs, pairs = coupling_summary(nc)
    out.update(cs)
    out["probe_r2"] = niche_probe(H, comp, sample)
    rf = run / f"rho_{stage}.parquet"
    if rf.exists():
        rho = pd.read_parquet(rf).iloc[:, 0].to_numpy()
        out.update(rho_mean=float(rho.mean()), rho_p90=float(np.quantile(rho, 0.9)))
    P = pd.read_parquet(run / f"programs_{stage}.parquet")
    prog_rows = []
    if P.shape[1]:
        B = P.to_numpy()
        G, K = B.shape
        eff = 1.0 / (B ** 2).sum(0)
        S = specificity(B)
        C = np.corrcoef(B, rowvar=False)
        out.update(eff_genes_median=float(np.median(eff)),
                   redundancy=float(np.abs(C[np.triu_indices(K, 1)]).mean()),
                   usage_cv=float(H.mean(0).std() / (H.mean(0).mean() + 1e-12)),
                   n_dead=int((H.mean(0) < 0.01 * H.mean(0).max()).sum()))
        hits = {lib: [] for lib in libs}
        for k in range(K):
            top = np.argsort(-S[:, k])[:N_TOP]
            row = dict(program=k, eff_genes=float(eff[k]), usage=float(H[:, k].mean()),
                       support=float((det[top[:20]] >= 0.05).mean()),
                       foreign_top=float(foreign[top].mean()), foreign_mass=float(B[foreign, k].sum()),
                       eta2_sample=float(e2[k]), top_genes=",".join(P.index[top]))
            if fm is not None:
                row.update(n1_top=float(fm[top].mean()), n1_mass=float(B[fm, k].sum()),
                           nbr_track=nbr_tracking(H[:, k], np.asarray(nbr_n[:, top].sum(1)).ravel(), sample))
                row["spill"] = bool(row["n1_top"] >= 0.3 or row["n1_mass"] >= 0.2)
            for lib, sets in libs.items():
                name, q, ov = enrich(top, sets, G)
                row.update({f"{lib}_set": name, f"{lib}_q": q, f"{lib}_overlap": ov})
                hits[lib].append(q < 0.05)
            prog_rows.append(row)
        pr = pd.DataFrame(prog_rows)
        out.update({f"hit_{lib}": float(np.mean(h)) for lib, h in hits.items()})
        if fm is not None:
            clean = ~pr["spill"].to_numpy()
            out.update(n_spill=int((~clean).sum()), nbr_track_max=float(pr["nbr_track"].max()),
                       n1_mass_max=float(pr["n1_mass"].max()),
                       **{f"hit_{lib}_clean": float(np.mean(np.asarray(h) & clean)) for lib, h in hits.items()})
            if len(pairs):
                pairs["spill"] = pairs["program"].map(dict(zip(pr["program"], pr["spill"])))
                out["n_coupled_null_clean"] = int((pairs["coupled_null"] & ~pairs["spill"]).sum())
        out.update(support_median=float(pr["support"].median()), foreign_top_mean=float(pr["foreign_top"].mean()),
                   foreign_mass_max=float(pr["foreign_mass"].max()),
                   n_distinct_hallmark=int(pr.loc[pr["hallmark_q"] < 0.05, "hallmark_set"].nunique()))
    return out, pd.DataFrame(prog_rows), pairs


def matched_cosine(A, B):
    """Mean cosine of Hungarian-matched program columns."""
    A = A / (np.linalg.norm(A, axis=0, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=0, keepdims=True) + 1e-12)
    C = A.T @ B
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].mean())


def foreign_genes(dataset_root: Path, genes, own):
    """Genes that are abundant markers of another cell type (>= 10 CP10k there, <= 1/10 of that in ``own``)."""
    prof = pd.read_parquet(dataset_root / "prep/type_profiles.parquet").reindex(genes)
    top = prof.max(1)
    return ((prof.idxmax(1) != own) & (top >= 10.0) & (prof[own] * 10.0 <= top)).to_numpy()


def main(dataset):
    root = ROOT / f"cache/{dataset}_st"
    out = root / "bench"
    out.mkdir(exist_ok=True)
    sub = ad.read_h5ad(root / "prep/sub.h5ad")
    raw = sub.layers["raw"] if "raw" in sub.layers else sub.X
    det = np.asarray((raw > 0).mean(0)).ravel()
    symbols = sub.var["human_symbol"] if "human_symbol" in sub.var else sub.var_names
    libs = load_libraries(np.asarray(symbols).astype(str))
    log({k: len(v) for k, v in libs.items()})
    compdf = sub.obsm["niche_composition"]
    types, comp = list(compdf.columns), compdf.to_numpy()
    own = sub.obs["cell_type"].astype(str).iloc[0]
    foreign = foreign_genes(root, list(sub.var_names), own)
    log(f"{dataset}: {sub.n_obs} cells x {sub.n_vars} genes; own type {own}; {foreign.sum()} foreign-marker genes")

    xy = np.asarray(sub.obsm["spatial"], float)
    fm = nbr_n = None
    if "nbr_expr" in sub.layers:
        nb = sub.layers["nbr_expr"].tocsr()
        own_cp, nb_cp = np.asarray(raw.sum(0)).ravel(), np.asarray(nb.sum(0)).ravel()
        own_cp, nb_cp = 1e4 * own_cp / own_cp.sum(), 1e4 * nb_cp / nb_cp.sum()
        fm = (nb_cp >= 2.0 * own_cp) & (nb_cp >= 1.0)            # = st_lib.local_marker_mask
        tot = np.asarray(nb.sum(1)).ravel()
        nbr_n = (sp.diags(1e4 / np.maximum(tot, 1.0)) @ nb).tocsc()
        log(f"{fm.sum()} genes fail the local-marker rule (neighbours >= 2x cell)")

    rows, progs, pairs, loaded = [], [], [], {}
    skip = {"prep", "bench", "resolvi", "stage1_scvi"}
    for run in sorted(r for r in root.glob("*/s*") if r.parent.name not in skip and r.is_dir()):
        arm, seed = run.parent.name, int(run.name[1:])
        for stage in ("pre", "post"):
            if not (run / f"activity_{stage}.parquet").exists():
                continue
            m, pr, pa = run_metrics(run, stage, sub, libs, det, foreign, comp, types, xy, fm, nbr_n)
            rows.append(dict(arm=arm, seed=seed, stage=stage, **m))
            if len(pr):
                progs.append(pr.assign(arm=arm, seed=seed, stage=stage))
                loaded[(arm, seed, stage)] = pd.read_parquet(run / f"programs_{stage}.parquet").to_numpy()
            if len(pa):
                pairs.append(pa.assign(arm=arm, seed=seed, stage=stage))
            log(f"  {arm}/s{seed}/{stage}: done")
    M = pd.DataFrame(rows)
    # seed stability and pre -> post shift
    stab = []
    for (arm, stage), g in M.groupby(["arm", "stage"]):
        seeds = [s for s in g["seed"] if (arm, s, stage) in loaded]
        cs = [matched_cosine(loaded[(arm, a, stage)], loaded[(arm, b, stage)])
              for a, b in itertools.combinations(seeds, 2)]
        stab.append(dict(arm=arm, stage=stage, seed_stability=float(np.mean(cs)) if cs else np.nan))
    shift = [dict(arm=a, seed=s, stage="post",
                  pre_post_cosine=float(np.mean(np.sum(
                      loaded[(a, s, "pre")] * loaded[(a, s, "post")], 0) / (
                      np.linalg.norm(loaded[(a, s, "pre")], axis=0) * np.linalg.norm(loaded[(a, s, "post")], axis=0)
                      + 1e-12))))
             for (a, s, st) in loaded if st == "post" and (a, s, "pre") in loaded]
    if shift:
        M = M.merge(pd.DataFrame(shift), on=["arm", "seed", "stage"], how="left")
    M.to_csv(out / "metrics.csv", index=False)
    if progs:
        pd.concat(progs).to_parquet(out / "programs_long.parquet")
    if pairs:
        pd.concat(pairs).to_parquet(out / "niche_coupling.parquet")
    num = M.drop(columns=["seed"]).groupby(["arm", "stage"]).mean(numeric_only=True)
    summ = num.reset_index().merge(pd.DataFrame(stab), on=["arm", "stage"], how="left")
    summ.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    cols = [c for c in ["arm", "stage", "nll_x", "nll_alpha", "nll_eta", "hit_hallmark", "hit_immune", "hit_monocyte",
                        "hit_bm", "n_distinct_hallmark", "support_median", "eff_genes_median", "redundancy",
                        "foreign_top_mean", "n_spill", "nbr_track_max", "hit_monocyte_clean", "hit_immune_clean",
                        "rho_mean", "probe_r2", "eta2_sample_max", "n_coupled_pairs", "n_coupled_null",
                        "n_coupled_null_clean",
                        "max_abs_median_rho", "pre_post_cosine", "seed_stability"] if c in summ]
    log(summ[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    main(p.parse_args().dataset)
