"""Supplementary nested HS4 cross-validation for the fixed BGE-base / v5 setup.

Usage: python scripts/pooled_cv.py (from any folder). Only the holdout
identifiers are used, to check that none entered the development sample.
"""
import json
from pathlib import Path

import pandas as pd
import sklearn

from helper import (C_GRID, INNER_FOLDS, N_BOOT, N_FOLDS, SEED, load_references,
                    make_folds, out_of_fold, score, score_oof, set_seed)
from train_logistic import load_embeddings

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "outputs"
EMBEDDINGS = ROOT / "embeddings/bge-base-en-v1.5_tokdefault"
HOLDOUT = ROOT / "samples/holdout_n900_seed2026.csv"
OUT = ROOT / "pooled_cv/bge-base-en-v1.5_tokdefault_seed0_codebook_v5"
# Same order as the final evaluation. Keep the first valid label for each CN8.
SAMPLES = ("random", "waugh_oversample", "bgebase_v5_ai_oversample", "ftbge_v6_core_oversample")


def development_pool(codes):
    frames, hashes = [], {}
    for sample in SAMPLES:
        path = ROOT / "labels" / f"{sample}_n1000_seed2026__codebook_v5" / "labels.csv"
        frame, hashes[str(path.relative_to(REPO))] = load_references(path, codes)
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    if rows.codebook_sha256.nunique(dropna=False) != 1 or rows.codebook_sha256.isna().any():
        raise ValueError("Expected one common codebook across all samples")
    conflicts = int((rows.groupby("cn8").label.nunique() > 1).sum())
    pool = rows.drop_duplicates("cn8", keep="first", ignore_index=True)
    holdout = pd.read_csv(HOLDOUT, usecols=["cn8"], dtype=str).cn8
    if len(holdout) != 900 or holdout.nunique() != 900 or not holdout.isin(codes.cn8).all():
        raise ValueError("Expected 900 distinct valid holdout codes")
    if pool.cn8.isin(holdout).any():
        raise ValueError("Holdout code in development pool")
    if len(pool) != 3100:
        raise ValueError(f"Expected 3,100 development codes, found {len(pool)}")
    # The original sampling weights are specific to each sampling design.
    pool["weight"] = 1.0
    return pool, hashes, conflicts


def main():
    set_seed(SEED)
    X, codes, emb = load_embeddings(EMBEDDINGS)
    pool, hashes, conflicts = development_pool(codes)
    ref, table = make_folds(pool, N_FOLDS, SEED)
    print(table.to_string())
    positions = pd.Index(codes.cn8).get_indexer(ref.cn8)
    if (positions < 0).any():
        raise ValueError("Missing embedding for a development code")
    oof, chosen = out_of_fold(X[positions], ref, N_FOLDS)
    if not oof.index.equals(ref.index) or oof.label.isna().any():
        raise ValueError("Expected one prediction per development code")
    ev, scores = score_oof(ref, oof)
    per_fold = pd.DataFrame([{
        "fold": fold, "codes": len(g), "HS4 headings": g.hs4.nunique(),
        "AI codes": (g.label != "7-None").sum(),
        "core-AI codes": g.level.isin(["Major", "Dedicated"]).sum(), **score(g)
    } for fold, g in ev.groupby("fold")])
    OUT.mkdir(parents=True, exist_ok=True)
    ev.to_csv(OUT / "oof_predictions.csv", index=False)
    scores.to_csv(OUT / "scores.csv")
    per_fold.to_csv(OUT / "fold_scores.csv", index=False)
    chosen.to_csv(OUT / "chosen_C.csv")
    table.to_csv(OUT / "fold_table.csv")
    (OUT / "run.json").write_text(json.dumps({
        "model": emb["model"], "embeddings": str(EMBEDDINGS.relative_to(REPO)), "sklearn": sklearn.__version__,
        "references_sha256_prefix": hashes, "deduplication": "first valid label in listed order",
        "conflicting_codes": conflicts, "development_codes": len(ref), "headings": ref.hs4.nunique(),
        "excluded_holdout": str(HOLDOUT.relative_to(REPO)), "seed": SEED, "outer_folds": N_FOLDS,
        "inner_folds": INNER_FOLDS, "C_grid": C_GRID, "bootstrap_draws": N_BOOT,
        "group": "hs4", "scoring": "unweighted pooled out-of-fold predictions",
    }, indent=2) + "\n")
    print(scores.round(3).to_string())
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
