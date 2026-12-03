"""Blinded LLM judge of the single-type programs (docs/V3_TRACKING.md). Run after ``bench_single_type.py``.

    python notebooks/v3/judge_single_type.py --dataset human_bm_raw --stage post [--reps 3]

Every program of every arm/seed is given a hashed id, shuffled together and scored 0-10 by the pinned judge on its
top-30 specificity genes plus evidence (co-expression in the RAW counts of the same cells, enriched gene sets).
Writes ``cache/<dataset>_st/bench/{judge_detail.csv, judge_summary.csv}``.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
sys.path.insert(0, str(ROOT / "scvi-tools-neural-nmf" / "notebooks"))

import anndata as ad
import numpy as np
import pandas as pd

PINNED = os.environ.get("V2_PINNED_JUDGE", "claude-sonnet-5-5")
CONTEXT = {"human": "classical monocytes in human bone marrow (Xenium 5K in situ data, 5,001-gene panel)",
           "mouse": "classical monocytes in mouse bone marrow (Xenium 5K in situ data, 5,052-gene panel)",
           "spleen": "red pulp macrophages in human spleen (Xenium Prime 5K in situ data, ~5,100-gene panel)"}


def main(dataset, stage, reps):
    import benchmark_modalities as bm
    from factor_evidence import build_factor_evidence
    from llm_scorers import FactorQualityScorer

    os.environ["CLAUDE_CONFIG_DIR"] = "/home/projects/nyosef/zvise/.claude-wis"
    root = ROOT / f"cache/{dataset}_st"
    out = root / "bench"
    P = pd.read_parquet(out / "programs_long.parquet")
    P = P[P["stage"] == stage]
    sub = ad.read_h5ad(root / "prep/sub.h5ad")
    if "raw" in sub.layers:
        sub.X = sub.layers["raw"]
    sym = (sub.var["human_symbol"] if "human_symbol" in sub.var else pd.Series(sub.var_names, index=sub.var_names))
    sub.var["judge_symbol"] = sym.astype(str).str.upper().to_numpy()
    g2s = dict(zip(sub.var_names, sub.var["judge_symbol"]))
    gs = ROOT / "scvi-tools-neural-nmf/notebooks/gene_sets"
    libraries = bm.load_libraries(str(gs / "lib1_immune.gmt"), str(gs / "lib2_monocyte.gmt"))
    rng = np.random.default_rng(0)
    cells = rng.choice(sub.n_obs, min(sub.n_obs, 20_000), replace=False)
    ev_adata = sub[np.sort(cells)].copy()

    detail = []
    for rep in range(1, reps + 1):
        payloads, key = {}, []
        for r in P.itertuples():
            genes = [g2s[g] for g in r.top_genes.split(",")]
            fid = "f" + hashlib.sha256(f"{dataset}|{r.arm}|{r.seed}|{r.program}|{stage}|{rep}".encode()).hexdigest()[:8]
            payloads[fid] = {"genes": genes,
                             "evidence": build_factor_evidence(genes, ev_adata, symbol_col="judge_symbol",
                                                               libraries=libraries)}
            key.append(dict(arm=r.arm, seed=r.seed, program=r.program, stage=stage, rep=rep, fid=fid))
        order = np.random.default_rng(rep).permutation(len(key))
        payloads = {key[i]["fid"]: payloads[key[i]["fid"]] for i in order}
        print(f"rep {rep}: {len(payloads)} programs from {P['arm'].nunique()} arms", flush=True)
        scorer = FactorQualityScorer(model=PINNED, backend="cli", cache_path=out / "judge_cache.pkl",
                                     cell_type_context=CONTEXT[next((k for k in ("mouse", "spleen") if dataset.startswith(k)), "human")],
                                     max_workers=4, batch_size=20, list_variant=f"st|{stage}|rep{rep}")
        res = scorer.score_factors(payloads)
        for k in key:
            r = res.get(k["fid"], {})
            detail.append(dict(k, quality=r.get("quality", np.nan), program_name=r.get("program"),
                               reason=r.get("reason")))
    D = pd.DataFrame(detail)
    D.to_csv(out / f"judge_detail_{stage}.csv", index=False)
    per_seed = D.groupby(["arm", "seed"])["quality"].mean().reset_index()
    S = per_seed.groupby("arm")["quality"].agg(["mean", "std", "count"]).rename(columns={"count": "n_seeds"})
    S["n_unscored"] = D.groupby("arm")["quality"].apply(lambda q: int(q.isna().sum()))
    S.to_csv(out / f"judge_summary_{stage}.csv")
    print(S.round(2).to_string(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--stage", default="post", choices=["pre", "post"])
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args()
    main(a.dataset, a.stage, a.reps)
